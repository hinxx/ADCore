/*
 * NDPluginProcessKernel.h
 *
 * Per-pixel processing code of NDPluginProcess.
 *
 * This file is private to NDPluginProcess.cpp and has no include guard on purpose: it is included
 * once per instruction set, each time inside a different namespace and with
 * ND_PROCESS_KERNEL_ATTR defined to the function attribute that selects the instruction set
 * (empty for the baseline build). The code is identical in every copy, only the instructions the
 * compiler may use differ, so all copies produce the same results.
 *
 * Every function that contains a loop over pixels must carry ND_PROCESS_KERNEL_ATTR.
 */

/* clang: do not merge a multiplication and an addition into a fused multiply-add, so that every
 * copy rounds the same way. gcc does not know this pragma; see ND_PROCESS_KERNEL_ATTR. */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

/**
 * Loads a block of data from the input array starting at the given offset.
 */
template <typename epicsType>
ND_PROCESS_KERNEL_ATTR void loadBlock(const void *pIn, size_t offset, double *pOut, size_t n)
{
    const epicsType *pData = (const epicsType *)pIn + offset;
    for (size_t i=0; i<n; i++) pOut[i] = (double)pData[i];
}

/**
 * Stores a block of data into the output array starting at the given offset.
 */
template <typename epicsType>
ND_PROCESS_KERNEL_ATTR void storeBlock(const double *pIn, void *pOut, size_t offset, size_t n)
{
    epicsType *pData = (epicsType *)pOut + offset;
    for (size_t i=0; i<n; i++) pData[i] = (epicsType)pIn[i];
}

/**
 * Stores a block of data as unsigned 32-bit integers.
 * The conversion goes through a signed 64-bit integer, so that a value that does not fit, such as
 * a negative one, wraps around in the same way whatever instructions the compiler uses. A plain
 * conversion from double to unsigned is undefined for such values, and wraps around with some
 * instruction sets and saturates with others.
 */
template <>
ND_PROCESS_KERNEL_ATTR void storeBlock<epicsUInt32>(const double *pIn, void *pOut, size_t offset, size_t n)
{
    epicsUInt32 *pData = (epicsUInt32 *)pOut + offset;
    for (size_t i=0; i<n; i++) pData[i] = (epicsUInt32)(epicsInt64)pIn[i];
}

/**
 * Stores a block of data as unsigned 64-bit integers; see the unsigned 32-bit version.
 * Values of 2^63 and above are converted after subtracting 2^63, values below it, including
 * negative ones, through a signed 64-bit integer.
 */
template <>
ND_PROCESS_KERNEL_ATTR void storeBlock<epicsUInt64>(const double *pIn, void *pOut, size_t offset, size_t n)
{
    epicsUInt64 *pData = (epicsUInt64 *)pOut + offset;
    const double two63 = 9223372036854775808.0;
    for (size_t i=0; i<n; i++) {
        double x = pIn[i];
        pData[i] = (x >= two63) ? ((epicsUInt64)(epicsInt64)(x - two63) + ((epicsUInt64)1 << 63))
                                : (epicsUInt64)(epicsInt64)x;
    }
}

/**
 * Returns a function pointer to the appropriate loadBlock function for the given NDDataType_t.
 * Returns NULL if the data type is not supported.
 */
static LoadBlockFn getLoadBlockFn(NDDataType_t dataType) {
    switch (dataType) {
        case NDInt8:    return loadBlock<epicsInt8>;
        case NDUInt8:   return loadBlock<epicsUInt8>;
        case NDInt16:   return loadBlock<epicsInt16>;
        case NDUInt16:  return loadBlock<epicsUInt16>;
        case NDInt32:   return loadBlock<epicsInt32>;
        case NDUInt32:  return loadBlock<epicsUInt32>;
        case NDInt64:   return loadBlock<epicsInt64>;
        case NDUInt64:  return loadBlock<epicsUInt64>;
        case NDFloat32: return loadBlock<epicsFloat32>;
        case NDFloat64: return loadBlock<epicsFloat64>;
        default:        return NULL;
    }
}

/**
 * Returns a function pointer to the appropriate storeBlock function for the given NDDataType_t.
 * Returns NULL if the data type is not supported.
 */
static StoreBlockFn getStoreBlockFn(NDDataType_t dataType) {
    switch (dataType) {
        case NDInt8:    return storeBlock<epicsInt8>;
        case NDUInt8:   return storeBlock<epicsUInt8>;
        case NDInt16:   return storeBlock<epicsInt16>;
        case NDUInt16:  return storeBlock<epicsUInt16>;
        case NDInt32:   return storeBlock<epicsInt32>;
        case NDUInt32:  return storeBlock<epicsUInt32>;
        case NDInt64:   return storeBlock<epicsInt64>;
        case NDUInt64:  return storeBlock<epicsUInt64>;
        case NDFloat32: return storeBlock<epicsFloat32>;
        case NDFloat64: return storeBlock<epicsFloat64>;
        default:        return NULL;
    }
}

/**
 * Background subtraction, flat field, offset/scale and high/low clipping for one block, in a
 * single loop. Which operations are present is a template argument, so each instantiation is a
 * branch-free loop that the compiler can vectorize, and the block is traversed once rather than
 * once per operation. The arithmetic and its order are the same as doing the operations one
 * after the other.
 *
 * STORAGE is the type the background and flat field multiplier are stored as, double or float.
 * The arithmetic is done in double in both cases.
 */
template <typename STORAGE, bool BG, bool FF, bool OS, bool HC, bool LC>
ND_PROCESS_KERNEL_ATTR void preFilterBlock(double *v, const void *pB, const void *pM, size_t n,
                    double offset, double scale,
                    double highClipThresh, double highClipValue,
                    double lowClipThresh, double lowClipValue)
{
    const STORAGE *b = (const STORAGE *)pB;
    const STORAGE *m = (const STORAGE *)pM;
    for (size_t i=0; i<n; i++) {
        double x = v[i];
        if (BG) x -= b[i];
        if (FF) x *= m[i];
        if (OS) x = (x + offset)*scale;
        if (HC) x = (x > highClipThresh) ? highClipValue : x;
        if (LC) x = (x < lowClipThresh)  ? lowClipValue  : x;
        v[i] = x;
    }
}

#undef PRE_FILTER_2
#undef PRE_FILTER_4
#undef PRE_FILTER_8
#define PRE_FILTER_2(S,a,b,c,d) preFilterBlock<S,a,b,c,d,false>, preFilterBlock<S,a,b,c,d,true>
#define PRE_FILTER_4(S,a,b,c)   PRE_FILTER_2(S,a,b,c,false), PRE_FILTER_2(S,a,b,c,true)
#define PRE_FILTER_8(S,a,b)     PRE_FILTER_4(S,a,b,false),   PRE_FILTER_4(S,a,b,true)
#undef PRE_FILTER_32
#define PRE_FILTER_32(S)        PRE_FILTER_8(S,false,false), PRE_FILTER_8(S,false,true), \
                                PRE_FILTER_8(S,true,false),  PRE_FILTER_8(S,true,true)
static const PreFilterBlockFn preFilterBlockFns[2][32] = {
    { PRE_FILTER_32(double) }, { PRE_FILTER_32(float) }
};

/** Returns the preFilterBlock instantiation for the enabled operations, NULL if there are none. */
static PreFilterBlockFn getPreFilterBlockFn(bool float32Storage, bool bg, bool ff, bool os, bool hc, bool lc) {
    int index = (bg ? 16 : 0) + (ff ? 8 : 0) + (os ? 4 : 0) + (hc ? 2 : 0) + (lc ? 1 : 0);
    return index ? preFilterBlockFns[float32Storage ? 1 : 0][index] : NULL;
}

/**
 * Recursive filter for one block. The tests for zero coefficients of the original code are
 * template arguments, so the loop body has no control flow and can be vectorized; a term with a
 * zero coefficient is skipped exactly as before.
 *
 * STORAGE is the type the filter is stored as, double or float. The arithmetic is done in double
 * in both cases; with float the new filter value is rounded to float when it is stored.
 */
template <typename STORAGE, bool HAVE_O1, bool HAVE_O2, bool HAVE_F1, bool HAVE_F2>
ND_PROCESS_KERNEL_ATTR void filterBlock(double *v, void *pF, size_t n,
                 double oOffset, double O1, double O2,
                 double fOffset, double F1, double F2)
{
    STORAGE *f = (STORAGE *)pF;
    for (size_t i=0; i<n; i++) {
        double newData = oOffset;
        if (HAVE_O1) newData += O1 * f[i];
        if (HAVE_O2) newData += O2 * v[i];
        double newFilter = fOffset;
        if (HAVE_F1) newFilter += F1 * f[i];
        if (HAVE_F2) newFilter += F2 * v[i];
        v[i] = newData;
        f[i] = (STORAGE)newFilter;
    }
}

#undef FILTER_2
#undef FILTER_4
#define FILTER_2(S,a,b,c) filterBlock<S,a,b,c,false>, filterBlock<S,a,b,c,true>
#define FILTER_4(S,a,b)   FILTER_2(S,a,b,false),      FILTER_2(S,a,b,true)
#undef FILTER_16
#define FILTER_16(S)      FILTER_4(S,false,false), FILTER_4(S,false,true), \
                          FILTER_4(S,true,false),  FILTER_4(S,true,true)
static const FilterBlockFn filterBlockFns[2][16] = {
    { FILTER_16(double) }, { FILTER_16(float) }
};

/** Returns the filterBlock instantiation for the non-zero coefficients. */
static FilterBlockFn getFilterBlockFn(bool float32Storage, double O1, double O2, double F1, double F2) {
    return filterBlockFns[float32Storage ? 1 : 0][(O1 ? 8 : 0) + (O2 ? 4 : 0) + (F1 ? 2 : 0) + (F2 ? 1 : 0)];
}

/**
 * Applies all enabled operations in a single pass over the elements [begin, end) of the data
 * 
 * \param[in] load Function pointer to the appropriate loadBlock function for the input data type.
 * \param[in] pIn Pointer to the input array.
 * \param[in] store Function pointer to the appropriate storeBlock function for the output data type.
 * \param[in] pOut Pointer to the output array.
 * \param[in] begin Index of the first element to process.
 * \param[in] end Index one past the last element to process. Elements are independent of each
 *            other, so different ranges of one array can be processed by different threads.
 * \param[in] autoOffsetScale Whether to automatically compute offset and scale.
 * \param[in,out] pMinValue Pointer to store the minimum value found (if autoOffsetScale is enabled).
 * \param[in,out] pMaxValue Pointer to store the maximum value found (if autoOffsetScale is enabled).
 * \param[in] pBackground Pointer to the background array, of type STORAGE (NULL if not used).
 * \param[in] pFlatFieldMult Pointer to the flat field multiplier array, of type STORAGE (NULL if not used).
 * \param[in] enableOffsetScale Whether to apply offset and scale.
 * \param[in] offset Offset value to apply.
 * \param[in] scale Scale value to apply.
 * \param[in] enableHighClip Whether to apply high clipping.
 * \param[in] highClipThresh Threshold for high clipping.
 * \param[in] highClipValue Value to set for high clipping.
 * \param[in] enableLowClip Whether to apply low clipping.
 * \param[in] lowClipThresh Threshold for low clipping.
 * \param[in] lowClipValue Value to set for low clipping.
 * \param[in,out] pFilter Pointer to the filter array, of type STORAGE (NULL if not used).
 * \param[in] initFilter Whether to initialize the filter with the processed data.
 * \param[in] resetFilter Whether to reset the filter.
 * \param[in] rOffset Recursive filter offset.
 * \param[in] rc1 Recursive filter coefficient 1.
 * \param[in] rc2 Recursive filter coefficient 2.
 * \param[in] oOffset Output offset.
 * \param[in] O1 Output coefficient 1.
 * \param[in] O2 Output coefficient 2.
 * \param[in] fOffset Filter offset.
 * \param[in] F1 Filter coefficient 1.
 * \param[in] F2 Filter coefficient 2.
 */
template <typename STORAGE>
ND_PROCESS_KERNEL_ATTR void processKernelT(LoadBlockFn load, const void *pIn, StoreBlockFn store, void *pOut, size_t begin, size_t end,
                   bool autoOffsetScale, double *pMinValue, double *pMaxValue,
                   const void *pBackground, const void *pFlatFieldMult,
                   bool enableOffsetScale, double offset, double scale,
                   bool enableHighClip, double highClipThresh, double highClipValue,
                   bool enableLowClip, double lowClipThresh, double lowClipValue,
                   void *pFilter, bool initFilter, bool resetFilter,
                   double rOffset, double rc1, double rc2,
                   double oOffset, double O1, double O2,
                   double fOffset, double F1, double F2)
{
    double v[processBlockSize];
    double minValue = 0, maxValue = 1;
    const bool float32Storage = (sizeof(STORAGE) == sizeof(float));
    const STORAGE *background = (const STORAGE *)pBackground;
    const STORAGE *flatFieldMult = (const STORAGE *)pFlatFieldMult;
    STORAGE *filter = (STORAGE *)pFilter;
    PreFilterBlockFn preFilter = getPreFilterBlockFn(float32Storage, background != NULL, flatFieldMult != NULL,
                                                     enableOffsetScale, enableHighClip, enableLowClip);
    FilterBlockFn filterFn = getFilterBlockFn(float32Storage, O1, O2, F1, F2);

    // Process the input array in blocks of size processBlockSize
    for (size_t start=begin; start<end; start+=processBlockSize) {
        size_t n = end - start;
        if (n > processBlockSize) n = processBlockSize;
        size_t i;

        // Get the next block of input data
        load(pIn, start, v, n);

        // Compute min and max values if auto offset/scale is enabled
        if (autoOffsetScale) {
            if (start == begin) minValue = maxValue = v[0];
            for (i=0; i<n; i++) {
                minValue = (v[i] < minValue) ? v[i] : minValue;
                maxValue = (v[i] > maxValue) ? v[i] : maxValue;
            }
        }
        // Background, flat field, offset/scale and clipping, in one loop over the block
        if (preFilter) {
            preFilter(v, background ? background + start : NULL,
                      flatFieldMult ? flatFieldMult + start : NULL, n,
                      offset, scale, highClipThresh, highClipValue, lowClipThresh, lowClipValue);
        }
        // Apply filter if provided
        if (filter) {
            STORAGE *f = filter + start;
            if (initFilter) {
                for (i=0; i<n; i++) f[i] = (STORAGE)v[i];
            }
            if (resetFilter) {
                for (i=0; i<n; i++) {
                    double newFilter = rOffset;
                    if (rc1) newFilter += rc1*f[i];
                    if (rc2) newFilter += rc2*v[i];
                    f[i] = (STORAGE)newFilter;
                }
            }
            filterFn(v, f, n, oOffset, O1, O2, fOffset, F1, F2);
        }
        // Store the processed block if a store function is provided
        if (store) store(v, pOut, start, n);
    }
    // Update the output min and max values
    *pMinValue = minValue;
    *pMaxValue = maxValue;
}

/**
 * Applies all enabled operations to the elements [begin, end) of the data; see processKernelT.
 * float32Storage tells whether the background, flat field multiplier and filter arrays are
 * stored as float (true) or double (false).
 */
ND_PROCESS_KERNEL_ATTR void processKernel(bool float32Storage,
                   LoadBlockFn load, const void *pIn, StoreBlockFn store, void *pOut, size_t begin, size_t end,
                   bool autoOffsetScale, double *pMinValue, double *pMaxValue,
                   const void *background, const void *flatFieldMult,
                   bool enableOffsetScale, double offset, double scale,
                   bool enableHighClip, double highClipThresh, double highClipValue,
                   bool enableLowClip, double lowClipThresh, double lowClipValue,
                   void *filter, bool initFilter, bool resetFilter,
                   double rOffset, double rc1, double rc2,
                   double oOffset, double O1, double O2,
                   double fOffset, double F1, double F2)
{
    if (float32Storage) {
        processKernelT<float>(load, pIn, store, pOut, begin, end, autoOffsetScale, pMinValue, pMaxValue,
                   background, flatFieldMult, enableOffsetScale, offset, scale,
                   enableHighClip, highClipThresh, highClipValue, enableLowClip, lowClipThresh, lowClipValue,
                   filter, initFilter, resetFilter, rOffset, rc1, rc2, oOffset, O1, O2, fOffset, F1, F2);
    } else {
        processKernelT<double>(load, pIn, store, pOut, begin, end, autoOffsetScale, pMinValue, pMaxValue,
                   background, flatFieldMult, enableOffsetScale, offset, scale,
                   enableHighClip, highClipThresh, highClipValue, enableLowClip, lowClipThresh, lowClipValue,
                   filter, initFilter, resetFilter, rOffset, rc1, rc2, oOffset, O1, O2, fOffset, F1, F2);
    }
}
