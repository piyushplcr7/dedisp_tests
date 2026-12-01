/*
 * PRESTO RFI mask (.mask and .stats) reader.
 *
 * Adapted from PRESTO (PulsaR Exploration and Search TOolkit) by Scott M. Ransom:
 *   - src/mask.c (read_mask, free_mask, calc_avgmedstd, determine_padvals)
 *   - src/misc_utils.c (split_root_suffix, avg_var)
 *   - src/sorter.c (compare_floats)
 * Source: https://github.com/scottransom/presto
 */

#include "rfimask_presto.h"
#include "barycenter_presto_utils.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* From PRESTO src/sorter.c */
static int compare_floats(const void *a, const void *b)
{
    const float *da = (const float *) a;
    const float *db = (const float *) b;

    return (*da > *db) - (*da < *db);
}

/* From PRESTO src/misc_utils.c (ALGORITHM AS 52, Appl. Statist. 1972) */
static void avg_var(const float *x, int n, double *mean, double *var)
{
    long i;
    double an = 0.0, an1 = 0.0, dx;

    if (n < 1) {
        fprintf(stderr, "Vector length must be > 0 in avg_var(). Exiting.\n");
        exit(1);
    } else {
        *mean = (double) x[0];
        *var = 0.0;
    }

    for (i = 1; i < n; i++) {
        an = (double) (i + 1);
        an1 = (double) i;
        dx = (x[i] - *mean) / an;
        *var += an * an1 * dx * dx;
        *mean += dx;
    }
    if (n > 1)
        *var /= (n - 1);
}

/* From PRESTO src/misc_utils.c (with path-length cap removed) */
static int split_root_suffix(const char *input, char **root, char **suffix)
{
    const char *sptr = NULL;
    size_t len, rootlen = 0, suffixlen = 0;

    len = strlen(input);
    sptr = strrchr(input, '.');
    if (sptr == NULL) {
        *root = (char *) calloc(len + 1, sizeof(char));
        memcpy(*root, input, len + 1);
        *suffix = NULL;
        return 0;
    } else {
        rootlen = (size_t) (sptr - input);
        *root = (char *) calloc(rootlen + 1, sizeof(char));
        memcpy(*root, input, rootlen);
        (*root)[rootlen] = '\0';
        suffixlen = len - rootlen - 1;
        *suffix = (char *) calloc(suffixlen + 1, sizeof(char));
        memcpy(*suffix, sptr + 1, suffixlen);
        (*suffix)[suffixlen] = '\0';
        return 1;
    }
}

/* From PRESTO src/mask.c */
void read_mask(const char *maskfilenm, mask *obsmask)
{
    FILE *infile;
    int ii;

    memset(obsmask, 0, sizeof(mask));
    infile = chkfopen((char *) maskfilenm, "rb");
    chkfread(&(obsmask->timesigma), sizeof(double), 1, infile);
    chkfread(&(obsmask->freqsigma), sizeof(double), 1, infile);
    chkfread(&(obsmask->mjd), sizeof(double), 1, infile);
    chkfread(&(obsmask->dtint), sizeof(double), 1, infile);
    chkfread(&(obsmask->lofreq), sizeof(double), 1, infile);
    chkfread(&(obsmask->dfreq), sizeof(double), 1, infile);
    chkfread(&(obsmask->numchan), sizeof(int), 1, infile);
    chkfread(&(obsmask->numint), sizeof(int), 1, infile);
    chkfread(&(obsmask->ptsperint), sizeof(int), 1, infile);
    chkfread(&(obsmask->num_zap_chans), sizeof(int), 1, infile);
    if (obsmask->num_zap_chans) {
        obsmask->zap_chans = (int *) malloc((size_t) obsmask->num_zap_chans * sizeof(int));
        chkfread(obsmask->zap_chans, sizeof(int), (size_t) obsmask->num_zap_chans, infile);
    }
    chkfread(&(obsmask->num_zap_ints), sizeof(int), 1, infile);
    if (obsmask->num_zap_ints) {
        obsmask->zap_ints = (int *) malloc((size_t) obsmask->num_zap_ints * sizeof(int));
        chkfread(obsmask->zap_ints, sizeof(int), (size_t) obsmask->num_zap_ints, infile);
    }
    obsmask->num_chans_per_int = (int *) malloc((size_t) obsmask->numint * sizeof(int));
    chkfread(obsmask->num_chans_per_int, sizeof(int), (size_t) obsmask->numint, infile);
    obsmask->chans = (int **) calloc((size_t) obsmask->numint, sizeof(int *));
    for (ii = 0; ii < obsmask->numint; ii++) {
        if (obsmask->num_chans_per_int[ii] > 0 &&
            obsmask->num_chans_per_int[ii] < obsmask->numchan) {
            obsmask->chans[ii] = (int *) malloc((size_t) obsmask->num_chans_per_int[ii] * sizeof(int));
            chkfread(obsmask->chans[ii], sizeof(int),
                     (size_t) obsmask->num_chans_per_int[ii], infile);
        } else if (obsmask->num_chans_per_int[ii] == obsmask->numchan) {
            int jj;
            obsmask->chans[ii] = (int *) malloc((size_t) obsmask->num_chans_per_int[ii] * sizeof(int));
            for (jj = 0; jj < obsmask->numchan; jj++)
                obsmask->chans[ii][jj] = jj;
        }
    }
    fclose(infile);
}

/* From PRESTO src/mask.c */
void free_mask(mask obsmask)
{
    int ii;

    if (obsmask.chans) {
        for (ii = 0; ii < obsmask.numint; ii++) {
            if (obsmask.chans[ii])
                free(obsmask.chans[ii]);
        }
        free(obsmask.chans);
    }
    if (obsmask.num_chans_per_int)
        free(obsmask.num_chans_per_int);
    if (obsmask.zap_chans)
        free(obsmask.zap_chans);
    if (obsmask.zap_ints)
        free(obsmask.zap_ints);
}

/* From PRESTO src/mask.c */
void calc_avgmedstd(const float *arr, int numarr, float fraction,
                    int step, float *avg, float *med, float *std)
{
    int ii, jj, len, start;
    float *tmparr;
    double davg, dvar;

    len = (int) (numarr * fraction + 0.5f);
    if (len > numarr || len < 1) {
        fprintf(stderr, "fraction (%g) out-of-bounds in calc_avgmedstd()\n", fraction);
        exit(1);
    }
    start = (numarr - len) / 2;
    tmparr = (float *) malloc((size_t) numarr * sizeof(float));
    for (ii = 0, jj = 0; ii < numarr; ii++, jj += step)
        tmparr[ii] = arr[jj];
    qsort(tmparr, (size_t) numarr, sizeof(float), compare_floats);
    avg_var(tmparr + start, len, &davg, &dvar);
    *avg = (float) davg;
    *med = tmparr[numarr / 2];
    *std = (float) sqrt(dvar);
    free(tmparr);
}

/* From PRESTO src/mask.c (with OpenMP over channels and safe fallback if .stats missing) */
int determine_padvals(const char *maskfilenm, const mask *obsmask, float *padvals)
{
    FILE *statsfile;
    int ii, numchan, numint, ptsperint, lobin, numbetween;
    float *dataavg;
    char *statsfilenm, *root, *suffix;

    if (split_root_suffix(maskfilenm, &root, &suffix) == 0) {
        free(root);
        fprintf(stderr, "\nThe mask filename (%s) must have a suffix!\n\n", maskfilenm);
        exit(1);
    }

    statsfilenm = (char *) calloc(strlen(root) + 7, sizeof(char));
    sprintf(statsfilenm, "%s.stats", root);
    free(root);
    free(suffix);

    printf("Attempting to read the data statistics from '%s'...\n", statsfilenm);
    statsfile = fopen(statsfilenm, "rb");
    free(statsfilenm);

    if (statsfile) {
        chkfread(&numchan, sizeof(int), 1, statsfile);
        chkfread(&numint, sizeof(int), 1, statsfile);
        chkfread(&ptsperint, sizeof(int), 1, statsfile);
        chkfread(&lobin, sizeof(int), 1, statsfile);
        chkfread(&numbetween, sizeof(int), 1, statsfile);

        size_t total = (size_t) numchan * (size_t) numint;
        dataavg = (float *) malloc(total * sizeof(float));
        /* Skip powers (read into buffer, then overwritten by averages) */
        chkfread(dataavg, sizeof(float), total, statsfile);
        /* Read per-interval channel averages */
        chkfread(dataavg, sizeof(float), total, statsfile);
        fclose(statsfile);

        /* Set the padding values equal to the mid-80% channel averages */
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (ii = 0; ii < numchan; ii++) {
            float tmp1, tmp2;
            calc_avgmedstd(dataavg + ii, numint, 0.8f, numchan,
                           padvals + ii, &tmp1, &tmp2);
        }
        printf("...succeeded. Set the padding values equal to the mid-80%% channel averages.\n");
        free(dataavg);
        return 1;
    } else {
        for (ii = 0; ii < obsmask->numchan; ii++)
            padvals[ii] = 0.0f;
        printf("...failed. Set the padding values to 0.\n");
        return 0;
    }
}
