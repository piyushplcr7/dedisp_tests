/*
 * PRESTO RFI mask (.mask and .stats) reader.
 *
 * Adapted from PRESTO (PulsaR Exploration and Search TOolkit) by Scott M. Ransom:
 *   - include/mask.h
 *   - src/mask.c (read_mask, free_mask, calc_avgmedstd, determine_padvals)
 *   - src/misc_utils.c (split_root_suffix, avg_var)
 *   - src/sorter.c (compare_floats)
 * Source: https://github.com/scottransom/presto
 */

#ifndef RFIMASK_PRESTO_H
#define RFIMASK_PRESTO_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MASK {
    double timesigma;       /* Cutoff time-domain sigma                */
    double freqsigma;       /* Cutoff freq-domain sigma                */
    double mjd;             /* MJD of time zero                        */
    double dtint;           /* Time in sec of each interval            */
    double lofreq;          /* Freq (MHz) of low channel               */
    double dfreq;           /* Channel width (MHz)                     */
    int numchan;            /* Number of channels                      */
    int numint;             /* Number of intervals                     */
    int ptsperint;          /* Points per interval                     */
    int num_zap_chans;      /* Number of full channels to zap          */
    int *zap_chans;         /* The channels to zap                     */
    int num_zap_ints;       /* Number of full intervals to zap         */
    int *zap_ints;          /* The intervals to zap                    */
    int *num_chans_per_int; /* Number of channels to zap per interval  */
    int **chans;            /* The channels to zap per interval        */
} mask;

/* Read the contents of a PRESTO rfifind .mask file into obsmask. */
void read_mask(const char *maskfilenm, mask *obsmask);

/* Free all heap allocations owned by obsmask. */
void free_mask(mask obsmask);

/*
 * Calculate the median and middle-'fraction' average and std deviation of
 * 'arr' (strided by 'step'). The input array is not modified.
 */
void calc_avgmedstd(const float *arr, int numarr, float fraction,
                    int step, float *avg, float *med, float *std);

/*
 * Determine per-channel replacement ("padding") values from the companion
 * rfifind .stats file (mid-80% trimmed mean of per-interval channel averages).
 * 'padvals' must be pre-allocated with length obsmask->numchan.
 * Returns 1 if the .stats file was read, or 0 if padvals were set to 0.0.
 */
int determine_padvals(const char *maskfilenm, const mask *obsmask, float *padvals);

#ifdef __cplusplus
}
#endif

#endif /* RFIMASK_PRESTO_H */
