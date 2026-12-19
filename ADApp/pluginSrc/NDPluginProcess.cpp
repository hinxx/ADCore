/*
 * NDPluginProcess.cpp
 *
 * Image processing plugin
 * Author: Mark Rivers
 *
 * Created March 12, 2010
 */

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include <iocsh.h>
#include <epicsThread.h>
#include <epicsEvent.h>
#include <epicsMutex.h>
#include <epicsGuard.h>
#include <epicsStdio.h>

#include "NDPluginProcess.h"

#include <epicsExport.h>

static const char *driverName="NDPluginProcess";

namespace {

// Block size used for processing chunks of the image at a time
// Keeping this small enough to fit into CPU cache speeds up processing performance
const size_t processBlockSize = 256;

// Types for function pointers used to load and store blocks of pixels
typedef void (*LoadBlockFn)(const void *pIn, size_t offset, double *pOut, size_t n);
typedef void (*StoreBlockFn)(const double *pIn, void *pOut, size_t offset, size_t n);

typedef void (*PreFilterBlockFn)(double *v, const void *b, const void *m, size_t n,
                                 double offset, double scale,
                                 double highClipThresh, double highClipValue,
                                 double lowClipThresh, double lowClipValue);

typedef void (*FilterBlockFn)(double *v, void *f, size_t n,
                              double oOffset, double O1, double O2,
                              double fOffset, double F1, double F2);

typedef LoadBlockFn  (*GetLoadBlockFn)(NDDataType_t dataType);
typedef StoreBlockFn (*GetStoreBlockFn)(NDDataType_t dataType);
typedef void (*ProcessKernelFn)(bool float32Storage,
                   LoadBlockFn load, const void *pIn, StoreBlockFn store, void *pOut, size_t begin, size_t end,
                   bool autoOffsetScale, double *pMinValue, double *pMaxValue,
                   const void *background, const void *flatFieldMult,
                   bool enableOffsetScale, double offset, double scale,
                   bool enableHighClip, double highClipThresh, double highClipValue,
                   bool enableLowClip, double lowClipThresh, double lowClipValue,
                   void *filter, bool initFilter, bool resetFilter,
                   double rOffset, double rc1, double rc2,
                   double oOffset, double O1, double O2,
                   double fOffset, double F1, double F2);

/* The baseline copy of the processing code, built with the compiler flags of this file */
namespace kernelBaseline {
#define ND_PROCESS_KERNEL_ATTR
#include "NDPluginProcessKernel.h"
#undef ND_PROCESS_KERNEL_ATTR
}

/* More copies built for AVX2 and for AVX-512, used when the CPU the IOC runs on supports them.
 * Only done for gcc and clang on x86, and only if the instruction set is not already enabled for
 * the whole file.
 *
 * All copies must give the same results as the baseline copy. AVX2 does not include fused
 * multiply-add, but AVX-512 does, and the compiler would use it to merge a multiplication and an
 * addition into one operation with a single rounding. That is turned off for the AVX-512 copy:
 * with the optimize attribute for gcc, and with the FP_CONTRACT pragma in the kernel file for
 * clang. */
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
#if !defined(__AVX2__)
#define ND_PROCESS_HAVE_AVX2_KERNEL 1
namespace kernelAVX2 {
#define ND_PROCESS_KERNEL_ATTR __attribute__((target("avx2")))
#include "NDPluginProcessKernel.h"
#undef ND_PROCESS_KERNEL_ATTR
}
#endif
#if !defined(__AVX512F__)
#define ND_PROCESS_HAVE_AVX512_KERNEL 1
namespace kernelAVX512 {
#define ND_PROCESS_AVX512_TARGET "avx512f,avx512dq,avx512bw,avx512vl,prefer-vector-width=512"
#if defined(__clang__)
#define ND_PROCESS_KERNEL_ATTR __attribute__((target(ND_PROCESS_AVX512_TARGET)))
#else
#define ND_PROCESS_KERNEL_ATTR __attribute__((target(ND_PROCESS_AVX512_TARGET), optimize("fp-contract=off")))
#endif
#include "NDPluginProcessKernel.h"
#undef ND_PROCESS_KERNEL_ATTR
#undef ND_PROCESS_AVX512_TARGET
}
#endif
#endif

/** The copy of the processing code selected for this CPU */
struct ProcessKernel {
    const char      *name;
    GetLoadBlockFn  getLoadBlockFn;
    GetStoreBlockFn getStoreBlockFn;
    ProcessKernelFn process;
};

/** Selects the processing code for the CPU we are running on.
  * The environment variable NDPLUGINPROCESS_KERNEL can limit the choice: "baseline" forces the
  * baseline copy, "avx2" does not use AVX-512. */
ProcessKernel selectProcessKernel() {
    ProcessKernel k = {"baseline", kernelBaseline::getLoadBlockFn, kernelBaseline::getStoreBlockFn,
                       kernelBaseline::processKernel};
#if defined(ND_PROCESS_HAVE_AVX2_KERNEL) || defined(ND_PROCESS_HAVE_AVX512_KERNEL)
    const char *force = getenv("NDPLUGINPROCESS_KERNEL");
    if (!force) force = "";
    if (strcmp(force, "baseline") == 0) return k;
    __builtin_cpu_init();
#endif
#ifdef ND_PROCESS_HAVE_AVX2_KERNEL
    if (__builtin_cpu_supports("avx2")) {
        ProcessKernel avx2 = {"AVX2", kernelAVX2::getLoadBlockFn, kernelAVX2::getStoreBlockFn,
                              kernelAVX2::processKernel};
        k = avx2;
    }
#endif
#ifdef ND_PROCESS_HAVE_AVX512_KERNEL
    if ((strcmp(force, "avx2") != 0) &&
        __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
        __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl")) {
        ProcessKernel avx512 = {"AVX-512", kernelAVX512::getLoadBlockFn, kernelAVX512::getStoreBlockFn,
                                kernelAVX512::processKernel};
        k = avx512;
    }
#endif
    return k;
}

const ProcessKernel kernel = selectProcessKernel();

// An array is only shared between threads if each thread gets at least this many elements
const size_t minElementsPerThread = 65536;

/** Everything the processing code needs to know about one array. One job is shared, read-only,
  * by all the threads that process the array. */
struct ProcessJob {
    LoadBlockFn load; const void *pIn; StoreBlockFn store; void *pOut;
    bool autoOffsetScale;
    bool float32Storage;    /* type of background, flatFieldMult and filter: float or double */
    const void *background, *flatFieldMult;
    bool enableOffsetScale; double offset, scale;
    bool enableHighClip; double highClipThresh, highClipValue;
    bool enableLowClip; double lowClipThresh, lowClipValue;
    void *filter; bool initFilter, resetFilter;
    double rOffset, rc1, rc2, oOffset, O1, O2, fOffset, F1, F2;
};

/** Processes elements [begin, end) of the array described by job. */
void runJob(const ProcessJob &job, size_t begin, size_t end, double *pMinValue, double *pMaxValue)
{
    kernel.process(job.float32Storage, job.load, job.pIn, job.store, job.pOut, begin, end,
                   job.autoOffsetScale, pMinValue, pMaxValue,
                   job.background, job.flatFieldMult,
                   job.enableOffsetScale, job.offset, job.scale,
                   job.enableHighClip, job.highClipThresh, job.highClipValue,
                   job.enableLowClip, job.lowClipThresh, job.lowClipValue,
                   job.filter, job.initFilter, job.resetFilter,
                   job.rOffset, job.rc1, job.rc2,
                   job.oOffset, job.O1, job.O2,
                   job.fOffset, job.F1, job.F2);
}

} // namespace

/** Worker threads that share the processing of one array.
  * The array is cut into contiguous ranges of elements, one per thread; the calling thread
  * processes the first range itself. Every element is computed exactly as it is with one thread,
  * because no element depends on another. Workers are created when first needed and then kept. */
class NDPluginProcessThreadPool {
public:
    NDPluginProcessThreadPool(const char *portName, int priority, int stackSize)
        : portName_(portName), priority_(priority), stackSize_(stackSize), pJob_(NULL) {}

    ~NDPluginProcessThreadPool() {
        for (size_t i=0; i<workers_.size(); i++) {
            workers_[i]->exit = true;
            workers_[i]->start.signal();
            workers_[i]->done.wait();
            delete workers_[i];
        }
    }

    /** Processes all nElements of the array described by job, using up to numThreads threads. */
    void run(const ProcessJob &job, size_t nElements, int numThreads, double *pMinValue, double *pMaxValue) {
        size_t threads = (numThreads > 1) ? (size_t)numThreads : 1;
        if (threads > nElements/minElementsPerThread) threads = nElements/minElementsPerThread;
        if (threads <= 1) {
            runJob(job, 0, nElements, pMinValue, pMaxValue);
            return;
        }
        /* Only one array at a time can use the workers */
        epicsGuard<epicsMutex> guard(mutex_);
        while (workers_.size() < threads-1) {
            if (!addWorker()) break;
        }
        threads = workers_.size() + 1;
        /* Ranges are a whole number of blocks, so that blocks are the same as with one thread */
        size_t perThread = ((nElements + threads - 1)/threads + processBlockSize - 1)/processBlockSize*processBlockSize;
        size_t used = 0;
        pJob_ = &job;
        for (size_t i=1; i<threads; i++) {
            size_t begin = i*perThread;
            if (begin >= nElements) break;
            Worker *w = workers_[i-1];
            w->begin = begin;
            w->end = (begin + perThread < nElements) ? begin + perThread : nElements;
            w->start.signal();
            used++;
        }
        runJob(job, 0, (perThread < nElements) ? perThread : nElements, pMinValue, pMaxValue);
        for (size_t i=0; i<used; i++) {
            Worker *w = workers_[i];
            w->done.wait();
            if (w->minValue < *pMinValue) *pMinValue = w->minValue;
            if (w->maxValue > *pMaxValue) *pMaxValue = w->maxValue;
        }
        pJob_ = NULL;
    }

private:
    struct Worker {
        NDPluginProcessThreadPool *pool;
        epicsEvent start, done;
        size_t begin, end;
        double minValue, maxValue;
        bool exit;
    };

    bool addWorker() {
        char name[80];
        Worker *w = new Worker;
        w->pool = this; w->begin = 0; w->end = 0; w->minValue = 0; w->maxValue = 1; w->exit = false;
        epicsSnprintf(name, sizeof(name), "%s_Proc%d", portName_, (int)workers_.size()+1);
        epicsThreadId id = epicsThreadCreate(name,
            priority_ ? priority_ : epicsThreadPriorityMedium,
            stackSize_ ? stackSize_ : epicsThreadGetStackSize(epicsThreadStackMedium),
            workerC, w);
        if (!id) {
            delete w;
            return false;
        }
        workers_.push_back(w);
        return true;
    }

    static void workerC(void *arg) {
        Worker *w = (Worker *)arg;
        for (;;) {
            w->start.wait();
            if (w->exit) break;
            runJob(*w->pool->pJob_, w->begin, w->end, &w->minValue, &w->maxValue);
            w->done.signal();
        }
        w->done.signal();
    }

    const char *portName_;
    int priority_, stackSize_;
    epicsMutex mutex_;
    std::vector<Worker *> workers_;
    const ProcessJob *pJob_;
};

namespace {

} // namespace


/** Callback function that is called by the NDArray driver with new NDArray data.
  * Does image processing.
  * \param[in] pArray  The NDArray from the callback.
  */
void NDPluginProcess::processCallbacks(NDArray *pArray)
{
    /* This function does array processing.
     * It is called with the mutex already locked.  It unlocks it during long calculations when private
     * structures don't need to be protected.
     */
    size_t i;
    NDArrayInfo arrayInfo;
    NDArray *pBackgroundLocal=NULL, *pFlatFieldMultLocal=NULL;
    size_t  nElements;
    size_t  dimSizes[ND_ARRAY_MAX_DIMS];
    int     saveBackground, enableBackground, validBackground;
    int     saveFlatField,  enableFlatField,  validFlatField;
    double  scaleFlatField;
    int     enableOffsetScale, autoOffsetScale;
    double  offset=0, scale=1, minValue, maxValue;
    double  lowClipThresh=0, highClipThresh=0;
    double  lowClipValue=0, highClipValue=0;
    int     enableLowClip, enableHighClip;
    int     resetFilter, autoResetFilter, filterCallbacks, doCallbacks=1;
    int     enableFilter, numFilter=0;
    int     dataType;
    int     anyProcess;
    double  oOffset=0, fOffset=0, rOffset=0, oScale=0, fScale=0;
    double  oc1=0, oc2=0, oc3=0, oc4=0;
    double  fc1=0, fc2=0, fc3=0, fc4=0;
    double  rc1=0, rc2=0;
    bool    initFilter = false;
    LoadBlockFn  load = NULL;
    StoreBlockFn store = NULL;
    void    *pOut = NULL;
    const void *background = NULL, *flatFieldMult = NULL;
    void    *filter = NULL;
    int     storagePrecision;
    bool    float32Storage;
    NDDataType_t storageType;
    double  O1 = 0, O2 = 0, F1 = 0, F2 = 0;
    int     numThreads;
    ProcessJob job;
    NDPluginProcessThreadPool *pPool = NULL;

    NDArray *pArrayOut = NULL;
    static const char* functionName = "processCallbacks";

    /* Call the base class method */
    NDPluginDriver::beginProcessCallbacks(pArray);

    /* Need to fetch all of these parameters while we still have the mutex */
    getIntegerParam(NDPluginProcessDataType,            &dataType);
    getIntegerParam(NDPluginProcessSaveBackground,      &saveBackground);
    getIntegerParam(NDPluginProcessEnableBackground,    &enableBackground);
    getIntegerParam(NDPluginProcessSaveFlatField,       &saveFlatField);
    getIntegerParam(NDPluginProcessEnableFlatField,     &enableFlatField);
    getDoubleParam (NDPluginProcessScaleFlatField,      &scaleFlatField);
    getIntegerParam(NDPluginProcessEnableOffsetScale,   &enableOffsetScale);
    getIntegerParam(NDPluginProcessAutoOffsetScale,     &autoOffsetScale);
    getIntegerParam(NDPluginProcessEnableLowClip,       &enableLowClip);
    getIntegerParam(NDPluginProcessEnableHighClip,      &enableHighClip);
    getIntegerParam(NDPluginProcessEnableFilter,        &enableFilter);
    getIntegerParam(NDPluginProcessResetFilter,         &resetFilter);
    getIntegerParam(NDPluginProcessAutoResetFilter,     &autoResetFilter);
    getIntegerParam(NDPluginProcessFilterCallbacks,     &filterCallbacks);
    getIntegerParam(NDPluginProcessNumThreads,          &numThreads);
    getIntegerParam(NDPluginProcessStoragePrecision,    &storagePrecision);
    float32Storage = (storagePrecision != 0);
    storageType = float32Storage ? NDFloat32 : NDFloat64;
    /* The worker threads are created the first time more than one thread is asked for */
    if ((numThreads > 1) && !this->pThreadPool) {
        this->pThreadPool = new NDPluginProcessThreadPool(this->portName, 0, 0);
    }
    pPool = (numThreads > 1) ? this->pThreadPool : NULL;

    if (enableOffsetScale) {
        getDoubleParam (NDPluginProcessScale,           &scale);
        getDoubleParam (NDPluginProcessOffset,          &offset);
    }
    if (enableLowClip) {
        getDoubleParam (NDPluginProcessLowClipThresh,   &lowClipThresh);
        getDoubleParam (NDPluginProcessLowClipValue,    &lowClipValue);
    }
    if (enableHighClip) {
        getDoubleParam (NDPluginProcessHighClipThresh,  &highClipThresh);
        getDoubleParam (NDPluginProcessHighClipValue,   &highClipValue);
    }
    if (resetFilter) {
        setIntegerParam(NDPluginProcessResetFilter, 0);
    }
    if (enableFilter) {
        getIntegerParam(NDPluginProcessNumFilter,       &numFilter);
        getDoubleParam (NDPluginProcessOOffset,         &oOffset);
        getDoubleParam (NDPluginProcessOScale,          &oScale);
        getDoubleParam (NDPluginProcessOC1,             &oc1);
        getDoubleParam (NDPluginProcessOC2,             &oc2);
        getDoubleParam (NDPluginProcessOC3,             &oc3);
        getDoubleParam (NDPluginProcessOC4,             &oc4);
        getDoubleParam (NDPluginProcessFOffset,         &fOffset);
        getDoubleParam (NDPluginProcessFScale,          &fScale);
        getDoubleParam (NDPluginProcessFC1,             &fc1);
        getDoubleParam (NDPluginProcessFC2,             &fc2);
        getDoubleParam (NDPluginProcessFC3,             &fc3);
        getDoubleParam (NDPluginProcessFC4,             &fc4);
        getDoubleParam (NDPluginProcessROffset,         &rOffset);
        getDoubleParam (NDPluginProcessRC1,             &rc1);
        getDoubleParam (NDPluginProcessRC2,             &rc2);
    }

    /* Special case for automatic data type */
    if (dataType == -1) dataType = (int)pArray->dataType;

    pArray->getInfo(&arrayInfo);
    nElements = arrayInfo.nElements;

    validBackground = 0;
    if (this->pBackground && (nElements == this->nBackgroundElements)) validBackground = 1;
    setIntegerParam(NDPluginProcessValidBackground, validBackground);
    validFlatField = 0;
    if (this->pFlatField && (nElements == this->nFlatFieldElements)) validFlatField = 1;
    setIntegerParam(NDPluginProcessValidFlatField, validFlatField);

    /* Hold references so writeInt32() can replace these arrays while we process without the lock */
    if (validBackground && enableBackground) {
        if (float32Storage) {
            /* Use a Float32 copy of the background, made the first time it is needed */
            if (!this->pBackgroundFloat32) {
                this->pNDArrayPool->convert(this->pBackground, &this->pBackgroundFloat32, NDFloat32);
            }
            pBackgroundLocal = this->pBackgroundFloat32;
        } else {
            pBackgroundLocal = this->pBackground;
        }
        if (pBackgroundLocal) {
            pBackgroundLocal->reserve();
        } else {
            asynPrint(this->pasynUserSelf, ASYN_TRACE_ERROR,
                "%s:%s cannot allocate Float32 background array; background not subtracted.\n",
                driverName, functionName);
        }
    }
    if (validFlatField && enableFlatField) {
        /* Cache scaleFlatField/flatField so the per-pixel work is a multiply instead of a divide */
        if (!this->pFlatFieldMult || (this->flatFieldMultScale != scaleFlatField) ||
            (this->pFlatFieldMult->dataType != storageType)) {
            if (this->pFlatFieldMult) this->pFlatFieldMult->release();
            this->pFlatFieldMult = this->pNDArrayPool->alloc(1, &nElements, storageType, 0, NULL);
            if (this->pFlatFieldMult) {
                const double *flatField = (const double *)this->pFlatField->pData;
                if (float32Storage) {
                    float *mult = (float *)this->pFlatFieldMult->pData;
                    for (i=0; i<nElements; i++) {
                        mult[i] = (float)((flatField[i] != 0.) ? scaleFlatField / flatField[i] : 1.0);
                    }
                } else {
                    double *mult = (double *)this->pFlatFieldMult->pData;
                    for (i=0; i<nElements; i++) {
                        mult[i] = (flatField[i] != 0.) ? scaleFlatField / flatField[i] : 1.0;
                    }
                }
                this->flatFieldMultScale = scaleFlatField;
            } else {
                asynPrint(this->pasynUserSelf, ASYN_TRACE_ERROR,
                    "%s:%s cannot allocate flat field array; flat field correction not applied.\n",
                    driverName, functionName);
            }
        }
        if (this->pFlatFieldMult) {
            pFlatFieldMultLocal = this->pFlatFieldMult;
            pFlatFieldMultLocal->reserve();
        }
    }

    anyProcess = ((enableBackground && validBackground) ||
                  (enableFlatField && validFlatField)   ||
                   enableOffsetScale                    ||
                   autoOffsetScale                      ||
                   enableHighClip                       ||
                   enableLowClip                        ||
                   enableFilter);

    /* Release the lock now that we are only doing things that don't involve memory other thread
     * cannot access */
    this->unlock();
    /* If no processing is to be done just convert the input array and do callbacks */
    if (!anyProcess) {
        /* Convert the array to the desired output data type */
        this->pNDArrayPool->convert(pArray, &pArrayOut, (NDDataType_t)dataType);
        goto doCallbacks;
    }

    // Based on the data type of the input array and requested output, get function pointers
    // that can be used to load/store blocks of pixels.
    load  = kernel.getLoadBlockFn(pArray->dataType);
    store = kernel.getStoreBlockFn((NDDataType_t)dataType);
    if (!pArray->codec.empty() || !load || !store) {
        asynPrint(this->pasynUserSelf, ASYN_TRACE_ERROR,
            "%s:%s Processing aborted; unsupported compressed data or data type.\n",
            driverName, functionName);
        goto doCallbacks;
    }

    // Get pointers to the background and flat field data if available
    if (pBackgroundLocal)    background    = pBackgroundLocal->pData;
    if (pFlatFieldMultLocal) flatFieldMult = pFlatFieldMultLocal->pData;

    for (i=0; i<(size_t)pArray->ndims; i++) dimSizes[i] = pArray->dims[i].size;

    // If we're filtering, check if the current filter array matches the input array size and allocate if necessary
    if (enableFilter) {
        if (this->pFilter) {
            NDArrayInfo filterInfo;
            this->pFilter->getInfo(&filterInfo);
            /* A filter of another size or storage type cannot be used; start a new one */
            if ((nElements != filterInfo.nElements) || (this->pFilter->dataType != storageType)) {
                this->pFilter->release();
                this->pFilter = NULL;
            }
        }
        if (!this->pFilter) {
            /* There is not a current filter array; it is seeded with the processed data */
            this->pFilter = this->pNDArrayPool->alloc(pArray->ndims, dimSizes, storageType, 0, NULL);
            if (NULL == this->pFilter) {
                asynPrint(this->pasynUserSelf, ASYN_TRACE_ERROR,
                    "%s:%s Processing aborted; cannot allocate an NDArray to store the filter.\n",
                    driverName,functionName);
                goto doCallbacks;
            }
            initFilter = true;
            resetFilter = 1;
        }
        if ((this->numFiltered >= numFilter) && autoResetFilter)
          resetFilter = 1;
        if (resetFilter) this->numFiltered = 0;
        if (this->numFiltered < numFilter) this->numFiltered++;
        filter = this->pFilter->pData;
        O1 = oScale * (oc1 + oc2/this->numFiltered);
        O2 = oScale * (oc3 + oc4/this->numFiltered);
        F1 = fScale * (fc1 + fc2/this->numFiltered);
        F2 = fScale * (fc3 + fc4/this->numFiltered);
        if ((this->numFiltered != numFilter) && filterCallbacks)
          doCallbacks = 0;
    }

    if (doCallbacks) {
        /* Write the processed data directly into an array of the desired output data type */
        pArrayOut = this->pNDArrayPool->alloc(pArray->ndims, dimSizes, (NDDataType_t)dataType, 0, NULL);
        if (NULL == pArrayOut) {
            asynPrint(this->pasynUserSelf, ASYN_TRACE_ERROR,
                "%s:%s Processing aborted; cannot allocate an NDArray for the output.\n",
                driverName, functionName);
            goto doCallbacks;
        }
        this->pNDArrayPool->copy(pArray, pArrayOut, false, true, false);
        pOut = pArrayOut->pData;
    } else {
        // Without callbacks, we set the store function to NULL so that the processed data is not stored anywhere
        store = NULL;
    }

    job.load = load;                    job.pIn = pArray->pData;
    job.store = store;                  job.pOut = pOut;
    job.autoOffsetScale = (autoOffsetScale != 0);
    job.float32Storage = float32Storage;
    job.background = background;        job.flatFieldMult = flatFieldMult;
    job.enableOffsetScale = (enableOffsetScale != 0);
    job.offset = offset;                job.scale = scale;
    job.enableHighClip = (enableHighClip != 0);
    job.highClipThresh = highClipThresh; job.highClipValue = highClipValue;
    job.enableLowClip = (enableLowClip != 0);
    job.lowClipThresh = lowClipThresh;  job.lowClipValue = lowClipValue;
    job.filter = filter;                job.initFilter = initFilter;
    job.resetFilter = (resetFilter != 0);
    job.rOffset = rOffset;              job.rc1 = rc1;      job.rc2 = rc2;
    job.oOffset = oOffset;              job.O1 = O1;        job.O2 = O2;
    job.fOffset = fOffset;              job.F1 = F1;        job.F2 = F2;
    if (pPool) {
        pPool->run(job, nElements, numThreads, &minValue, &maxValue);
    } else {
        runJob(job, 0, nElements, &minValue, &maxValue);
    }

    // If auto offset and scale is enabled, update the scale and offset based on the processed data
    if (autoOffsetScale && (NULL != pArrayOut) && (maxValue > minValue)) {
        pArrayOut->getInfo(&arrayInfo);
        double maxScale = pow(2., arrayInfo.bytesPerElement*8) - 1;
        scale = maxScale /(maxValue-minValue);
        offset = -minValue;
        setDoubleParam (NDPluginProcessScale,             scale);
        setDoubleParam (NDPluginProcessOffset,            offset);
        setDoubleParam (NDPluginProcessLowClipThresh,     0);
        setDoubleParam (NDPluginProcessHighClipThresh,    maxScale);
        setIntegerParam(NDPluginProcessEnableOffsetScale, 1);
        setIntegerParam(NDPluginProcessEnableLowClip,     1);
        setIntegerParam(NDPluginProcessEnableHighClip,    1);
    }

    doCallbacks:
    // Release any local background or flat field arrays
    if (pBackgroundLocal)    pBackgroundLocal->release();
    if (pFlatFieldMultLocal) pFlatFieldMultLocal->release();

    /* We must exit with the mutex locked */
    this->lock();

    if (doCallbacks && (NULL != pArrayOut)) {
        NDPluginDriver::endProcessCallbacks(pArrayOut, false, true);
    } else if (NULL != pArrayOut) {
        pArrayOut->release();
    }

    setIntegerParam(NDPluginProcessNumFiltered, this->numFiltered);
    if (autoOffsetScale && this->pArrays[0] != NULL) {
        setIntegerParam(NDPluginProcessAutoOffsetScale, 0);
    }
    callParamCallbacks();
}

/** Destructor; stops the worker threads. */
NDPluginProcess::~NDPluginProcess()
{
    delete this->pThreadPool;
}

/** Called when asyn clients call pasynInt32->write().
  * This function performs actions for some parameters.
  * For all parameters it sets the value in the parameter library and calls any registered callbacks..
  * \param[in] pasynUser pasynUser structure that encodes the reason and address.
  * \param[in] value Value to write. */
asynStatus NDPluginProcess::writeInt32(asynUser *pasynUser, epicsInt32 value)
{
    int function = pasynUser->reason;
    int addr=0;
    NDArrayInfo arrayInfo;
    asynStatus status = asynSuccess;
    static const char *functionName = "writeInt32";

    status = getAddress(pasynUser, &addr); if (status != asynSuccess) return(status);

    /* Set the parameter in the parameter library. */
    status = (asynStatus) setIntegerParam(addr, function, value);

    if (function == NDPluginProcessSaveBackground) {
        setIntegerParam(NDPluginProcessSaveBackground, 0);
        if (this->pBackground) this->pBackground->release();
        this->pBackground = NULL;
        if (this->pBackgroundFloat32) this->pBackgroundFloat32->release();
        this->pBackgroundFloat32 = NULL;
        setIntegerParam(NDPluginProcessValidBackground, 0);
        if (this->pArrays[0]) {
            /* Make a copy of the current array, converted to double type */
            this->pNDArrayPool->convert(this->pArrays[0], &this->pBackground, NDFloat64);
            this->pBackground->getInfo(&arrayInfo);
            this->nBackgroundElements = arrayInfo.nElements;
            setIntegerParam(NDPluginProcessValidBackground, 1);
        }
    } else if (function == NDPluginProcessNumThreads) {
        int maxThreads = epicsThreadGetCPUs();
        if (value < 1) value = 1;
        if (value > maxThreads) value = maxThreads;
        setIntegerParam(NDPluginProcessNumThreads, value);
    } else if (function == NDPluginProcessSaveFlatField) {
        setIntegerParam(NDPluginProcessSaveFlatField, 0);
        if (this->pFlatField) this->pFlatField->release();
        this->pFlatField = NULL;
        if (this->pFlatFieldMult) this->pFlatFieldMult->release();
        this->pFlatFieldMult = NULL;
        setIntegerParam(NDPluginProcessValidFlatField, 0);
        if (this->pArrays[0]) {
            /* Make a copy of the current array, converted to double type */
            this->pNDArrayPool->convert(this->pArrays[0], &this->pFlatField, NDFloat64);
            this->pFlatField->getInfo(&arrayInfo);
            this->nFlatFieldElements = arrayInfo.nElements;
            setIntegerParam(NDPluginProcessValidFlatField, 1);
        }
    } else {
        /* If this parameter belongs to a base class call its method */
        if (function < FIRST_NDPLUGIN_PROCESS_PARAM)
            status = NDPluginDriver::writeInt32(pasynUser, value);
    }

    /* Do callbacks so higher layers see any changes */
    status = (asynStatus) callParamCallbacks(addr);

    if (status)
        epicsSnprintf(pasynUser->errorMessage, pasynUser->errorMessageSize,
                  "%s:%s: status=%d, function=%d, value=%d",
                  driverName, functionName, status, function, value);
    else
        asynPrint(pasynUser, ASYN_TRACEIO_DRIVER,
              "%s:%s: function=%d, value=%d\n",
              driverName, functionName, function, value);
    return status;
}



/** Constructor for NDPluginProcess; most parameters are simply passed to NDPluginDriver::NDPluginDriver.
  * After calling the base class constructor this method sets reasonable default values for all of the
  * parameters.
  * \param[in] portName The name of the asyn port driver to be created.
  * \param[in] queueSize The number of NDArrays that the input queue for this plugin can hold when
  *            NDPluginDriverBlockingCallbacks=0.  Larger queues can decrease the number of dropped arrays,
  *            at the expense of more NDArray buffers being allocated from the underlying driver's NDArrayPool.
  * \param[in] blockingCallbacks Initial setting for the NDPluginDriverBlockingCallbacks flag.
  *            0=callbacks are queued and executed by the callback thread; 1 callbacks execute in the thread
  *            of the driver doing the callbacks.
  * \param[in] NDArrayPort Name of asyn port driver for initial source of NDArray callbacks.
  * \param[in] NDArrayAddr asyn port driver address for initial source of NDArray callbacks.
  * \param[in] maxBuffers The maximum number of NDArray buffers that the NDArrayPool for this driver is
  *            allowed to allocate. Set this to -1 to allow an unlimited number of buffers.
  * \param[in] maxMemory The maximum amount of memory that the NDArrayPool for this driver is
  *            allowed to allocate. Set this to -1 to allow an unlimited amount of memory.
  * \param[in] priority The thread priority for the asyn port driver thread if ASYN_CANBLOCK is set in asynFlags.
  * \param[in] stackSize The stack size for the asyn port driver thread if ASYN_CANBLOCK is set in asynFlags.
  */
NDPluginProcess::NDPluginProcess(const char *portName, int queueSize, int blockingCallbacks,
                         const char *NDArrayPort, int NDArrayAddr,
                         int maxBuffers, size_t maxMemory,
                         int priority, int stackSize)
    /* Invoke the base class constructor */
    : NDPluginDriver(portName, queueSize, blockingCallbacks,
                   NDArrayPort, NDArrayAddr, 1, maxBuffers, maxMemory,
                   asynInt32ArrayMask | asynFloat64ArrayMask | asynGenericPointerMask,
                   asynInt32ArrayMask | asynFloat64ArrayMask | asynGenericPointerMask,
                   ASYN_MULTIDEVICE, 1, priority, stackSize, 1),
    numFiltered(0)
{
    //static const char *functionName = "NDPluginProcess";

    /* Background array subtraction */
    createParam(NDPluginProcessSaveBackgroundString,    asynParamInt32,     &NDPluginProcessSaveBackground);
    createParam(NDPluginProcessEnableBackgroundString,  asynParamInt32,     &NDPluginProcessEnableBackground);
    createParam(NDPluginProcessValidBackgroundString,   asynParamInt32,     &NDPluginProcessValidBackground);

    /* Flat field normalization */
    createParam(NDPluginProcessSaveFlatFieldString,     asynParamInt32,     &NDPluginProcessSaveFlatField);
    createParam(NDPluginProcessEnableFlatFieldString,   asynParamInt32,     &NDPluginProcessEnableFlatField);
    createParam(NDPluginProcessValidFlatFieldString,    asynParamInt32,     &NDPluginProcessValidFlatField);
    createParam(NDPluginProcessScaleFlatFieldString,    asynParamFloat64,   &NDPluginProcessScaleFlatField);

    /* High and low clipping */
    createParam(NDPluginProcessLowClipThreshString,     asynParamFloat64,   &NDPluginProcessLowClipThresh);
    createParam(NDPluginProcessLowClipValueString,      asynParamFloat64,   &NDPluginProcessLowClipValue);
    createParam(NDPluginProcessEnableLowClipString,     asynParamInt32,     &NDPluginProcessEnableLowClip);
    createParam(NDPluginProcessHighClipThreshString,    asynParamFloat64,   &NDPluginProcessHighClipThresh);
    createParam(NDPluginProcessHighClipValueString,     asynParamFloat64,   &NDPluginProcessHighClipValue);
    createParam(NDPluginProcessEnableHighClipString,    asynParamInt32,     &NDPluginProcessEnableHighClip);

    /* Scale and offset */
    createParam(NDPluginProcessEnableOffsetScaleString, asynParamInt32,     &NDPluginProcessEnableOffsetScale);
    createParam(NDPluginProcessAutoOffsetScaleString,   asynParamInt32,     &NDPluginProcessAutoOffsetScale);
    createParam(NDPluginProcessScaleString,             asynParamFloat64,   &NDPluginProcessScale);
    createParam(NDPluginProcessOffsetString,            asynParamFloat64,   &NDPluginProcessOffset);

    /* Frame filtering */
    createParam(NDPluginProcessEnableFilterString,      asynParamInt32,     &NDPluginProcessEnableFilter);
    createParam(NDPluginProcessResetFilterString,       asynParamInt32,     &NDPluginProcessResetFilter);
    createParam(NDPluginProcessAutoResetFilterString,   asynParamInt32,     &NDPluginProcessAutoResetFilter);
    createParam(NDPluginProcessFilterCallbacksString,   asynParamInt32,     &NDPluginProcessFilterCallbacks);
    createParam(NDPluginProcessNumFilterString,         asynParamInt32,     &NDPluginProcessNumFilter);
    createParam(NDPluginProcessNumFilteredString,       asynParamInt32,     &NDPluginProcessNumFiltered);
    createParam(NDPluginProcessOOffsetString,           asynParamFloat64,   &NDPluginProcessOOffset);
    createParam(NDPluginProcessOScaleString,            asynParamFloat64,   &NDPluginProcessOScale);
    createParam(NDPluginProcessOC1String,               asynParamFloat64,   &NDPluginProcessOC1);
    createParam(NDPluginProcessOC2String,               asynParamFloat64,   &NDPluginProcessOC2);
    createParam(NDPluginProcessOC3String,               asynParamFloat64,   &NDPluginProcessOC3);
    createParam(NDPluginProcessOC4String,               asynParamFloat64,   &NDPluginProcessOC4);
    createParam(NDPluginProcessFOffsetString,           asynParamFloat64,   &NDPluginProcessFOffset);
    createParam(NDPluginProcessFScaleString,            asynParamFloat64,   &NDPluginProcessFScale);
    createParam(NDPluginProcessFC1String,               asynParamFloat64,   &NDPluginProcessFC1);
    createParam(NDPluginProcessFC2String,               asynParamFloat64,   &NDPluginProcessFC2);
    createParam(NDPluginProcessFC3String,               asynParamFloat64,   &NDPluginProcessFC3);
    createParam(NDPluginProcessFC4String,               asynParamFloat64,   &NDPluginProcessFC4);
    createParam(NDPluginProcessROffsetString,           asynParamFloat64,   &NDPluginProcessROffset);
    createParam(NDPluginProcessRC1String,               asynParamFloat64,   &NDPluginProcessRC1);
    createParam(NDPluginProcessRC2String,               asynParamFloat64,   &NDPluginProcessRC2);

    /* Output data type */
    createParam(NDPluginProcessDataTypeString,          asynParamInt32,     &NDPluginProcessDataType);
    createParam(NDPluginProcessNumThreadsString,        asynParamInt32,     &NDPluginProcessNumThreads);
    createParam(NDPluginProcessStoragePrecisionString,  asynParamInt32,     &NDPluginProcessStoragePrecision);
    createParam(NDPluginProcessKernelString,            asynParamOctet,     &NDPluginProcessKernel);

    this->pBackground = NULL;
    this->pFlatField  = NULL;
    this->pFlatFieldMult = NULL;
    this->flatFieldMultScale = 0.;
    this->pFilter     = NULL;
    this->pThreadPool = NULL;
    this->pBackgroundFloat32 = NULL;
    setIntegerParam(NDPluginProcessNumThreads, 1);
    setIntegerParam(NDPluginProcessStoragePrecision, 0);
    setStringParam(NDPluginProcessKernel, kernel.name);
    setIntegerParam(NDPluginProcessValidBackground, 0);
    setIntegerParam(NDPluginProcessValidFlatField, 0);
    setIntegerParam(NDPluginProcessAutoOffsetScale, 0);

    /* Set the plugin type string */
    setStringParam(NDPluginDriverPluginType, "NDPluginProcess");

    // Enable ArrayCallbacks.
    // This plugin currently ignores this setting and always does callbacks, so make the setting reflect the behavior
    setIntegerParam(NDArrayCallbacks, 1);

    /* Try to connect to the array port */
    connectToArrayPort();
}

/** Configuration command */
extern "C" int NDProcessConfigure(const char *portName, int queueSize, int blockingCallbacks,
                                 const char *NDArrayPort, int NDArrayAddr,
                                 int maxBuffers, size_t maxMemory,
                                 int priority, int stackSize)
{
    NDPluginProcess *pPlugin = new NDPluginProcess(portName, queueSize, blockingCallbacks, NDArrayPort, NDArrayAddr,
                                                   maxBuffers, maxMemory, priority, stackSize);
    return pPlugin->start();
}

/* EPICS iocsh shell commands */
static const iocshArg initArg0 = { "portName",iocshArgString};
static const iocshArg initArg1 = { "frame queue size",iocshArgInt};
static const iocshArg initArg2 = { "blocking callbacks",iocshArgInt};
static const iocshArg initArg3 = { "NDArrayPort",iocshArgString};
static const iocshArg initArg4 = { "NDArrayAddr",iocshArgInt};
static const iocshArg initArg5 = { "maxBuffers",iocshArgInt};
static const iocshArg initArg6 = { "maxMemory",iocshArgInt};
static const iocshArg initArg7 = { "priority",iocshArgInt};
static const iocshArg initArg8 = { "stackSize",iocshArgInt};
static const iocshArg * const initArgs[] = {&initArg0,
                                            &initArg1,
                                            &initArg2,
                                            &initArg3,
                                            &initArg4,
                                            &initArg5,
                                            &initArg6,
                                            &initArg7,
                                            &initArg8};
static const iocshFuncDef initFuncDef = {"NDProcessConfigure",9,initArgs};
static void initCallFunc(const iocshArgBuf *args)
{
    NDProcessConfigure(args[0].sval, args[1].ival, args[2].ival,
                       args[3].sval, args[4].ival, args[5].ival,
                       args[6].ival, args[7].ival, args[8].ival);
}

extern "C" void NDProcessRegister(void)
{
    iocshRegister(&initFuncDef,initCallFunc);
}

extern "C" {
epicsExportRegistrar(NDProcessRegister);
}
