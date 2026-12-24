/* Copyright (c) 2024 Jean-Marc Valin
 * Copyright (c) 2018 Gregor Richards
 * Copyright (c) 2017 Mozilla */
/*
   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:

   - Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

   - Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   ``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE FOUNDATION OR
   CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
   EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
   PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
   PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
   LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
   NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
*/

#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include "kiss_fft.h"
#include "common.h"
#include "denoise.h"
#include <math.h>
#include "rnnoise.h"
#include "pitch.h"
#include "arch.h"
#include "rnn.h"
#include "cpu_support.h"

#define SQUARE(x) ((x)*(x))


#ifndef TRAINING
#define TRAINING 0
#endif


/* ERB bandwidths going in reverse from 20 kHz and then replacing the 700 and 800
   with just 750 because having 32 bands is convenient for the DNN. 
   B(1)=400;
   for k=2:35
     B(k) = B(k-1) - max(2, round(24.7*(4.37*B(k-1)/20+1)/50));
   end
   printf("%d, ", B(end:-1:1));
   printf("\n")
*/
const int eband20ms[NB_BANDS+2] = {
/*0 100 200 300 400 500 600 750 900 1.1 1.2 1.4 1.6 1.8 2.1 2.4 2.7 3.0 3.4 3.9 4.4 4.9  5.5  6.2  7.0  7.9  8.8  9.9 11.2 12.6 14.1 15.9 17.8 20.0*/
  0, 2,  4,  6,  8,  10, 12, 15, 18, 21, 24, 28, 32, 36, 41, 47, 53, 60, 68, 77, 87, 98, 110, 124, 140, 157, 176, 198, 223, 251, 282, 317, 356, 400};

/* Precomputed exact binary32 triangular-band interpolation fractions:
   eband_frac[eband20ms[i] + j] == (float)j / (eband20ms[i+1] - eband20ms[i])
   for i in [0, NB_BANDS] and j in [0, band_size - 1]. */
static const float eband_frac[400] = {
  0.f, 0.5f, 0.f, 0.5f, 0.f, 0.5f, 0.f, 0.5f,
  0.f, 0.5f, 0.f, 0.5f, 0.f, 0.333333343f, 0.666666687f, 0.f,
  0.333333343f, 0.666666687f, 0.f, 0.333333343f, 0.666666687f, 0.f, 0.333333343f, 0.666666687f,
  0.f, 0.25f, 0.5f, 0.75f, 0.f, 0.25f, 0.5f, 0.75f,
  0.f, 0.25f, 0.5f, 0.75f, 0.f, 0.200000003f, 0.400000006f, 0.600000024f,
  0.800000012f, 0.f, 0.166666672f, 0.333333343f, 0.5f, 0.666666687f, 0.833333313f, 0.f,
  0.166666672f, 0.333333343f, 0.5f, 0.666666687f, 0.833333313f, 0.f, 0.142857149f, 0.285714298f,
  0.428571433f, 0.571428597f, 0.714285731f, 0.857142866f, 0.f, 0.125f, 0.25f, 0.375f,
  0.5f, 0.625f, 0.75f, 0.875f, 0.f, 0.111111112f, 0.222222224f, 0.333333343f,
  0.444444448f, 0.555555582f, 0.666666687f, 0.777777791f, 0.888888896f, 0.f, 0.100000001f, 0.200000003f,
  0.300000012f, 0.400000006f, 0.5f, 0.600000024f, 0.699999988f, 0.800000012f, 0.899999976f, 0.f,
  0.0909090936f, 0.181818187f, 0.272727281f, 0.363636374f, 0.454545468f, 0.545454562f, 0.636363626f, 0.727272749f,
  0.818181813f, 0.909090936f, 0.f, 0.0833333358f, 0.166666672f, 0.25f, 0.333333343f, 0.416666657f,
  0.5f, 0.583333313f, 0.666666687f, 0.75f, 0.833333313f, 0.916666687f, 0.f, 0.0714285746f,
  0.142857149f, 0.214285716f, 0.285714298f, 0.357142866f, 0.428571433f, 0.5f, 0.571428597f, 0.642857134f,
  0.714285731f, 0.785714269f, 0.857142866f, 0.928571403f, 0.f, 0.0625f, 0.125f, 0.1875f,
  0.25f, 0.3125f, 0.375f, 0.4375f, 0.5f, 0.5625f, 0.625f, 0.6875f,
  0.75f, 0.8125f, 0.875f, 0.9375f, 0.f, 0.0588235296f, 0.117647059f, 0.176470593f,
  0.235294119f, 0.294117659f, 0.352941185f, 0.411764711f, 0.470588237f, 0.529411793f, 0.588235319f, 0.647058845f,
  0.70588237f, 0.764705896f, 0.823529422f, 0.882352948f, 0.941176474f, 0.f, 0.0526315793f, 0.105263159f,
  0.157894731f, 0.210526317f, 0.263157904f, 0.315789461f, 0.368421048f, 0.421052635f, 0.473684222f, 0.526315808f,
  0.578947365f, 0.631578922f, 0.684210539f, 0.736842096f, 0.789473712f, 0.842105269f, 0.894736826f, 0.947368443f,
  0.f, 0.0454545468f, 0.0909090936f, 0.13636364f, 0.181818187f, 0.227272734f, 0.272727281f, 0.318181813f,
  0.363636374f, 0.409090906f, 0.454545468f, 0.5f, 0.545454562f, 0.590909064f, 0.636363626f, 0.681818187f,
  0.727272749f, 0.772727251f, 0.818181813f, 0.863636374f, 0.909090936f, 0.954545438f, 0.f, 0.0399999991f,
  0.0799999982f, 0.119999997f, 0.159999996f, 0.200000003f, 0.239999995f, 0.280000001f, 0.319999993f, 0.360000014f,
  0.400000006f, 0.439999998f, 0.479999989f, 0.519999981f, 0.560000002f, 0.600000024f, 0.639999986f, 0.680000007f,
  0.720000029f, 0.75999999f, 0.800000012f, 0.839999974f, 0.879999995f, 0.920000017f, 0.959999979f, 0.f,
  0.0357142873f, 0.0714285746f, 0.107142858f, 0.142857149f, 0.178571433f, 0.214285716f, 0.25f, 0.285714298f,
  0.321428567f, 0.357142866f, 0.392857134f, 0.428571433f, 0.464285702f, 0.5f, 0.535714269f, 0.571428597f,
  0.607142866f, 0.642857134f, 0.678571403f, 0.714285731f, 0.75f, 0.785714269f, 0.821428597f, 0.857142866f,
  0.892857134f, 0.928571403f, 0.964285731f, 0.f, 0.0322580636f, 0.0645161271f, 0.0967741907f, 0.129032254f,
  0.161290318f, 0.193548381f, 0.225806445f, 0.258064508f, 0.290322572f, 0.322580636f, 0.354838699f, 0.387096763f,
  0.419354826f, 0.45161289f, 0.483870953f, 0.516129017f, 0.54838711f, 0.580645144f, 0.612903237f, 0.645161271f,
  0.677419364f, 0.709677398f, 0.741935492f, 0.774193525f, 0.806451619f, 0.838709652f, 0.870967746f, 0.90322578f,
  0.935483873f, 0.967741907f, 0.f, 0.0285714287f, 0.0571428575f, 0.0857142881f, 0.114285715f, 0.142857149f,
  0.171428576f, 0.200000003f, 0.22857143f, 0.257142872f, 0.285714298f, 0.314285725f, 0.342857152f, 0.371428579f,
  0.400000006f, 0.428571433f, 0.45714286f, 0.485714287f, 0.514285743f, 0.54285717f, 0.571428597f, 0.600000024f,
  0.628571451f, 0.657142878f, 0.685714304f, 0.714285731f, 0.742857158f, 0.771428585f, 0.800000012f, 0.828571439f,
  0.857142866f, 0.885714293f, 0.914285719f, 0.942857146f, 0.971428573f, 0.f, 0.025641026f, 0.051282052f,
  0.0769230798f, 0.102564104f, 0.128205135f, 0.15384616f, 0.179487184f, 0.205128208f, 0.230769232f, 0.256410271f,
  0.282051295f, 0.307692319f, 0.333333343f, 0.358974367f, 0.384615391f, 0.410256416f, 0.43589744f, 0.461538464f,
  0.487179488f, 0.512820542f, 0.538461566f, 0.56410259f, 0.589743614f, 0.615384638f, 0.641025662f, 0.666666687f,
  0.692307711f, 0.717948735f, 0.743589759f, 0.769230783f, 0.794871807f, 0.820512831f, 0.846153855f, 0.871794879f,
  0.897435904f, 0.923076928f, 0.948717952f, 0.974358976f, 0.f, 0.0227272734f, 0.0454545468f, 0.0681818202f,
  0.0909090936f, 0.113636367f, 0.13636364f, 0.159090906f, 0.181818187f, 0.204545453f, 0.227272734f, 0.25f,
  0.272727281f, 0.295454532f, 0.318181813f, 0.340909094f, 0.363636374f, 0.386363626f, 0.409090906f, 0.431818187f,
  0.454545468f, 0.477272719f, 0.5f, 0.522727251f, 0.545454562f, 0.568181813f, 0.590909064f, 0.613636374f,
  0.636363626f, 0.659090936f, 0.681818187f, 0.704545438f, 0.727272749f, 0.75f, 0.772727251f, 0.795454562f,
  0.818181813f, 0.840909064f, 0.863636374f, 0.886363626f, 0.909090936f, 0.931818187f, 0.954545438f, 0.977272749f
};


struct DenoiseState {
  RNNoise model;
#if !TRAINING
  int arch;
#endif
  float analysis_mem[FRAME_SIZE];
  int memid;
  float synthesis_mem[FRAME_SIZE];
  float pitch_buf[PITCH_BUF_SIZE];
  float pitch_enh_buf[PITCH_BUF_SIZE];
  float last_gain;
  int last_period;
  float mem_hp_x[2];
  float lastg[NB_BANDS];
  RNNState rnn;
  kiss_fft_cpx delayed_X[FREQ_SIZE];
  kiss_fft_cpx delayed_P[FREQ_SIZE];
  float delayed_Ex[NB_BANDS], delayed_Ep[NB_BANDS];
  float delayed_Exp[NB_BANDS];

};

static void compute_band_energy(float *bandE, const kiss_fft_cpx *X) {
  int i;
  float sum[NB_BANDS+2] = {0};
  for (i=0;i<NB_BANDS+1;i++)
  {
    int k;
    int start = eband20ms[i];
    int end = eband20ms[i+1];
    float s0 = sum[i];
    float s1 = 0;
    for (k=start;k<end;k++) {
      float frac = eband_frac[k];
      float tmp = SQUARE(X[k].r);
      tmp += SQUARE(X[k].i);
      s0 += (1.f-frac)*tmp;
      s1 += frac*tmp;
    }
    sum[i] = s0;
    sum[i+1] = s1;
  }
  sum[1] = (sum[0]+sum[1])*2/3;
  sum[NB_BANDS] = (sum[NB_BANDS]+sum[NB_BANDS+1])*2/3;
  for (i=0;i<NB_BANDS;i++)
  {
    bandE[i] = sum[i+1];
  }
}

static void compute_band_corr(float *bandE, const kiss_fft_cpx *X, const kiss_fft_cpx *P) {
  int i;
  float sum[NB_BANDS+2] = {0};
  for (i=0;i<NB_BANDS+1;i++)
  {
    int k;
    int start = eband20ms[i];
    int end = eband20ms[i+1];
    float s0 = sum[i];
    float s1 = 0;
    for (k=start;k<end;k++) {
      float frac = eband_frac[k];
      float tmp = X[k].r * P[k].r;
      tmp += X[k].i * P[k].i;
      s0 += (1.f-frac)*tmp;
      s1 += frac*tmp;
    }
    sum[i] = s0;
    sum[i+1] = s1;
  }
  sum[1] = (sum[0]+sum[1])*2/3;
  sum[NB_BANDS] = (sum[NB_BANDS]+sum[NB_BANDS+1])*2/3;
  for (i=0;i<NB_BANDS;i++)
  {
    bandE[i] = sum[i+1];
  }
}

static void interp_band_gain(float *g, const float *bandE) {
  int i, k;
  for (k=0;k<eband20ms[1];k++) g[k] = bandE[0];
  for (i=1;i<NB_BANDS;i++)
  {
    int start = eband20ms[i];
    int end = eband20ms[i+1];
    float e0 = bandE[i-1];
    float e1 = bandE[i];
    for (k=start;k<end;k++) {
      float frac = eband_frac[k];
      g[k] = (1.f-frac)*e0 + frac*e1;
    }
  }
  for (k=eband20ms[NB_BANDS];k<eband20ms[NB_BANDS+1];k++) g[k] = bandE[NB_BANDS-1];
  RNN_CLEAR(g + eband20ms[NB_BANDS+1], FREQ_SIZE - eband20ms[NB_BANDS+1]);
}

extern const float rnn_dct_table[];
extern const kiss_fft_state rnn_kfft;
extern const float rnn_half_window[];

static void dct(float *out, const float *in) {
  int i, j;
  float acc[NB_BANDS] = {0};
  const double scale = sqrt(2./22);
  for (j=0;j<NB_BANDS;j++) {
    float xj = in[j];
    const float *row = &rnn_dct_table[j*NB_BANDS];
    for (i=0;i<NB_BANDS;i++) {
      acc[i] += xj * row[i];
    }
  }
  for (i=0;i<NB_BANDS;i++) {
    out[i] = (float)(acc[i] * scale);
  }
}

#if 0
static void idct(float *out, const float *in) {
  int i;
  for (i=0;i<NB_BANDS;i++) {
    int j;
    float sum = 0;
    for (j=0;j<NB_BANDS;j++) {
      sum += in[j] * rnn_dct_table[i*NB_BANDS + j];
    }
    out[i] = sum*sqrt(2./22);
  }
}
#endif

static void forward_transform(kiss_fft_cpx *out, const float *in) {
  int i;
  kiss_fft_cpx x[WINDOW_SIZE];
  kiss_fft_cpx y[WINDOW_SIZE];
  for (i=0;i<WINDOW_SIZE;i++) {
    x[i].r = in[i];
    x[i].i = 0;
  }
  rnn_fft(&rnn_kfft, x, y, 0);
  for (i=0;i<FREQ_SIZE;i++) {
    out[i] = y[i];
  }
}

static void inverse_transform(float *out, const kiss_fft_cpx *in) {
  int i;
  kiss_fft_cpx x[WINDOW_SIZE];
  kiss_fft_cpx y[WINDOW_SIZE];
  for (i=0;i<FREQ_SIZE;i++) {
    x[i] = in[i];
  }
  for (;i<WINDOW_SIZE;i++) {
    x[i].r = x[WINDOW_SIZE - i].r;
    x[i].i = -x[WINDOW_SIZE - i].i;
  }
  rnn_fft(&rnn_kfft, x, y, 0);
  /* output in reverse order for IFFT. */
  out[0] = WINDOW_SIZE*y[0].r;
  for (i=1;i<WINDOW_SIZE;i++) {
    out[i] = WINDOW_SIZE*y[WINDOW_SIZE - i].r;
  }
}

static void apply_window(float *x) {
  int i;
  for (i=0;i<FRAME_SIZE;i++) {
    x[i] *= rnn_half_window[i];
    x[WINDOW_SIZE - 1 - i] *= rnn_half_window[i];
  }
}

struct RNNModel {
  /* Set either blob or const_blob. */
  const void *const_blob;
  void *blob;
  int blob_len;
  FILE *file;
};

RNNModel *rnnoise_model_from_buffer(const void *ptr, int len) {
  RNNModel *model;
  model = malloc(sizeof(*model));
  model->blob = NULL;
  model->const_blob = ptr;
  model->blob_len = len;
  return model;
}

RNNModel *rnnoise_model_from_filename(const char *filename) {
  RNNModel *model;
  FILE *f = fopen(filename, "rb");
  model = rnnoise_model_from_file(f);
  model->file = f;
  return model;
}

RNNModel *rnnoise_model_from_file(FILE *f) {
  RNNModel *model;
  model = malloc(sizeof(*model));
  model->file = NULL;

  fseek(f, 0, SEEK_END);
  model->blob_len = ftell(f);
  fseek(f, 0, SEEK_SET);

  model->const_blob = NULL;
  model->blob = malloc(model->blob_len);
  if (fread(model->blob, model->blob_len, 1, f) != 1)
  {
    rnnoise_model_free(model);
    return NULL;
  }
  return model;
}

void rnnoise_model_free(RNNModel *model) {
  if (model->file != NULL) fclose(model->file);
  if (model->blob != NULL) free(model->blob);
  free(model);
}

int rnnoise_get_size(void) {
  return sizeof(DenoiseState);
}

int rnnoise_get_frame_size(void) {
  return FRAME_SIZE;
}

int rnnoise_init(DenoiseState *st, RNNModel *model) {
  memset(st, 0, sizeof(*st));
#if !TRAINING
  if (model != NULL) {
    WeightArray *list;
    int ret = 1;
    parse_weights(&list, model->blob ? model->blob : model->const_blob, model->blob_len);
    if (list != NULL) {
      ret = init_rnnoise(&st->model, list);
      opus_free(list);
    }
    if (ret != 0) return -1;
  }
#ifndef USE_WEIGHTS_FILE
  else {
    int ret = init_rnnoise(&st->model, rnnoise_arrays);
    if (ret != 0) return -1;
  }
#endif
  st->arch = rnn_select_arch();
#else
  (void)model;
#endif
  return 0;
}

DenoiseState *rnnoise_create(RNNModel *model) {
  int ret;
  DenoiseState *st;
  st = malloc(rnnoise_get_size());
  ret = rnnoise_init(st, model);
  if (ret != 0) {
    free(st);
    return NULL;
  }
  return st;
}

void rnnoise_destroy(DenoiseState *st) {
  free(st);
}

#if TRAINING
extern int lowpass;
extern int band_lp;
#endif

void rnn_frame_analysis(DenoiseState *st, kiss_fft_cpx *X, float *Ex, const float *in) {
  int i;
  float x[WINDOW_SIZE];
  RNN_COPY(x, st->analysis_mem, FRAME_SIZE);
  for (i=0;i<FRAME_SIZE;i++) x[FRAME_SIZE + i] = in[i];
  RNN_COPY(st->analysis_mem, in, FRAME_SIZE);
  apply_window(x);
  forward_transform(X, x);
#if TRAINING
  for (i=lowpass;i<FREQ_SIZE;i++)
    X[i].r = X[i].i = 0;
#endif
  compute_band_energy(Ex, X);
}

int rnn_compute_frame_features(DenoiseState *st, kiss_fft_cpx *X, kiss_fft_cpx *P,
                                  float *Ex, float *Ep, float *Exp, float *features, const float *in) {
  int i;
  float E = 0;
  float Ly[NB_BANDS];
  float p[WINDOW_SIZE];
  float pitch_buf[PITCH_BUF_SIZE>>1];
  int pitch_index;
  float gain;
  float *(pre[1]);
  float follow, logMax;
  rnn_frame_analysis(st, X, Ex, in);
  RNN_MOVE(st->pitch_buf, &st->pitch_buf[FRAME_SIZE], PITCH_BUF_SIZE-FRAME_SIZE);
  RNN_COPY(&st->pitch_buf[PITCH_BUF_SIZE-FRAME_SIZE], in, FRAME_SIZE);
  pre[0] = &st->pitch_buf[0];
  rnn_pitch_downsample(pre, pitch_buf, PITCH_BUF_SIZE, 1);
  rnn_pitch_search(pitch_buf+(PITCH_MAX_PERIOD>>1), pitch_buf, PITCH_FRAME_SIZE,
               PITCH_MAX_PERIOD-3*PITCH_MIN_PERIOD, &pitch_index);
  pitch_index = PITCH_MAX_PERIOD-pitch_index;

  gain = rnn_remove_doubling(pitch_buf, PITCH_MAX_PERIOD, PITCH_MIN_PERIOD,
          PITCH_FRAME_SIZE, &pitch_index, st->last_period, st->last_gain);
  st->last_period = pitch_index;
  st->last_gain = gain;
  for (i=0;i<WINDOW_SIZE;i++)
    p[i] = st->pitch_buf[PITCH_BUF_SIZE-WINDOW_SIZE-pitch_index+i];
  apply_window(p);
  forward_transform(P, p);
  compute_band_energy(Ep, P);
  compute_band_corr(Exp, X, P);
  for (i=0;i<NB_BANDS;i++) Exp[i] = Exp[i]/sqrt(.001+Ex[i]*Ep[i]);
  dct(&features[NB_BANDS], Exp);
  features[2*NB_BANDS] = .01*(pitch_index-300);
  logMax = -2;
  follow = -2;
  for (i=0;i<NB_BANDS;i++) {
    Ly[i] = log10(1e-2+Ex[i]);
    Ly[i] = MAX16(logMax-7, MAX16(follow-1.5, Ly[i]));
    logMax = MAX16(logMax, Ly[i]);
    follow = MAX16(follow-1.5, Ly[i]);
    E += Ex[i];
  }
  if (!TRAINING && E < 0.04) {
    /* If there's no audio, avoid messing up the state. */
    RNN_CLEAR(features, NB_FEATURES);
    return 1;
  }
  dct(features, Ly);
  features[0] -= 12;
  features[1] -= 4;
  return TRAINING && E < 0.1;
}

static void frame_synthesis(DenoiseState *st, float *out, const kiss_fft_cpx *y) {
  float x[WINDOW_SIZE];
  int i;
  inverse_transform(x, y);
  apply_window(x);
  for (i=0;i<FRAME_SIZE;i++) out[i] = x[i] + st->synthesis_mem[i];
  RNN_COPY(st->synthesis_mem, &x[FRAME_SIZE], FRAME_SIZE);
}

void rnn_biquad(float *y, float mem[2], const float *x, const float *b, const float *a, int N) {
  int i;
  const double b0 = b[0], b1 = b[1];
  const double a0 = a[0], a1 = a[1];
  float m0 = mem[0], m1 = mem[1];
  for (i=0;i<N;i++) {
    float xi, yi;
    double xd, yd;
    xi = x[i];
    yi = xi + m0;
    xd = (double)xi;
    yd = (double)yi;
    m0 = (float)(m1 + (b0*xd - a0*yd));
    m1 = (float)(b1*xd - a1*yd);
    y[i] = yi;
  }
  mem[0] = m0;
  mem[1] = m1;
}

void rnn_pitch_filter(kiss_fft_cpx *X, const kiss_fft_cpx *P, const float *Ex, const float *Ep,
                  const float *Exp, const float *g) {
  int i;
  float r[NB_BANDS];
  float rf[FREQ_SIZE] = {0};
  float newE[NB_BANDS];
  float norm[NB_BANDS];
  float normf[FREQ_SIZE]={0};
  for (i=0;i<NB_BANDS;i++) {
#if 0
    if (Exp[i]>g[i]) r[i] = 1;
    else r[i] = Exp[i]*(1-g[i])/(.001 + g[i]*(1-Exp[i]));
    r[i] = MIN16(1, MAX16(0, r[i]));
#else
    if (Exp[i]>g[i]) r[i] = 1;
    else r[i] = SQUARE(Exp[i])*(1-SQUARE(g[i]))/(.001 + SQUARE(g[i])*(1-SQUARE(Exp[i])));
    r[i] = sqrt(MIN16(1, MAX16(0, r[i])));
#endif
    r[i] *= sqrt(Ex[i]/(1e-8+Ep[i]));
  }
  interp_band_gain(rf, r);
  for (i=0;i<FREQ_SIZE;i++) {
    X[i].r += rf[i]*P[i].r;
    X[i].i += rf[i]*P[i].i;
  }
  compute_band_energy(newE, X);
  for (i=0;i<NB_BANDS;i++) {
    norm[i] = sqrt(Ex[i]/(1e-8+newE[i]));
  }
  interp_band_gain(normf, norm);
  for (i=0;i<FREQ_SIZE;i++) {
    X[i].r *= normf[i];
    X[i].i *= normf[i];
  }
}

float rnnoise_process_frame(DenoiseState *st, float *out, const float *in) {
  int i;
  kiss_fft_cpx X[FREQ_SIZE];
  kiss_fft_cpx P[FREQ_SIZE];
  float x[FRAME_SIZE];
  float Ex[NB_BANDS], Ep[NB_BANDS];
  float Exp[NB_BANDS];
  float features[NB_FEATURES];
  float g[NB_BANDS];
  float gf[FREQ_SIZE]={1};
  float vad_prob = 0;
  int silence;
  static const float a_hp[2] = {-1.99599, 0.99600};
  static const float b_hp[2] = {-2, 1};
  rnn_biquad(x, st->mem_hp_x, in, b_hp, a_hp, FRAME_SIZE);
  silence = rnn_compute_frame_features(st, X, P, Ex, Ep, Exp, features, x);

  if (!silence) {
#if !TRAINING
    compute_rnn(&st->model, &st->rnn, g, &vad_prob, features, st->arch);
#endif
    rnn_pitch_filter(st->delayed_X, st->delayed_P, st->delayed_Ex, st->delayed_Ep, st->delayed_Exp, g);
    for (i=0;i<NB_BANDS;i++) {
      float alpha = .6f;
      /* Cap the decay at 0.6 per frame, corresponding to an RT60 of 135 ms.
         That avoids unnaturally quick attenuation. */
      g[i] = MAX16(g[i], alpha*st->lastg[i]);
      /* Compensate for energy change across frame when computing the threshold gain.
         Avoids leaking noise when energy increases (e.g. transient noise). */
      st->lastg[i] = MIN16(1.f, g[i]*(st->delayed_Ex[i]+1e-3)/(Ex[i]+1e-3));
    }
    interp_band_gain(gf, g);
#if 1
    for (i=0;i<FREQ_SIZE;i++) {
      st->delayed_X[i].r *= gf[i];
      st->delayed_X[i].i *= gf[i];
    }
#endif
  }
  frame_synthesis(st, out, st->delayed_X);

  RNN_COPY(st->delayed_X, X, FREQ_SIZE);
  RNN_COPY(st->delayed_P, P, FREQ_SIZE);
  RNN_COPY(st->delayed_Ex, Ex, NB_BANDS);
  RNN_COPY(st->delayed_Ep, Ep, NB_BANDS);
  RNN_COPY(st->delayed_Exp, Exp, NB_BANDS);
  return vad_prob;
}

