/*Copyright (c) 2003-2004, Mark Borgerding
  Lots of modifications by Jean-Marc Valin
  Copyright (c) 2005-2007, Xiph.Org Foundation
  Copyright (c) 2008,      Xiph.Org Foundation, CSIRO

  All rights reserved.

  Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions are met:

    * Redistributions of source code must retain the above copyright notice,
       this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright notice,
       this list of conditions and the following disclaimer in the
       documentation and/or other materials provided with the distribution.

  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
  AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
  IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
  ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
  LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
  CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
  SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
  INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
  CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
  ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
  POSSIBILITY OF SUCH DAMAGE.*/

/* This code is originally from Mark Borgerding's KISS-FFT but has been
   heavily modified to better suit Opus */

#ifndef SKIP_CONFIG_H
#  ifdef HAVE_CONFIG_H
#    include "config.h"
#  endif
#endif

#include "_kiss_fft_guts.h"
#define CUSTOM_MODES

/* The guts header contains all the multiplication and addition macros that are defined for
   complex numbers.  It also declares the kf_ internal functions.
*/

static void kf_bfly2(
                     kiss_fft_cpx * Fout,
                     int m,
                     int N
                    )
{
   kiss_fft_cpx * Fout2;
   int i;
   (void)m;
#ifdef CUSTOM_MODES
   if (m==1)
   {
      celt_assert(m==1);
      for (i=0;i<N;i++)
      {
         kiss_fft_cpx t;
         Fout2 = Fout + 1;
         t = *Fout2;
         C_SUB( *Fout2 ,  *Fout , t );
         C_ADDTO( *Fout ,  t );
         Fout += 2;
      }
   } else
#endif
   {
      opus_val16 tw;
      tw = QCONST16(0.7071067812f, 15);
      /* We know that m==4 here because the radix-2 is just after a radix-4 */
      celt_assert(m==4);
      for (i=0;i<N;i++)
      {
         kiss_fft_cpx t;
         Fout2 = Fout + 4;
         t = Fout2[0];
         C_SUB( Fout2[0] ,  Fout[0] , t );
         C_ADDTO( Fout[0] ,  t );

         t.r = S_MUL(ADD32_ovflw(Fout2[1].r, Fout2[1].i), tw);
         t.i = S_MUL(SUB32_ovflw(Fout2[1].i, Fout2[1].r), tw);
         C_SUB( Fout2[1] ,  Fout[1] , t );
         C_ADDTO( Fout[1] ,  t );

         t.r = Fout2[2].i;
         t.i = -Fout2[2].r;
         C_SUB( Fout2[2] ,  Fout[2] , t );
         C_ADDTO( Fout[2] ,  t );

         t.r = S_MUL(SUB32_ovflw(Fout2[3].i, Fout2[3].r), tw);
         t.i = S_MUL(NEG32_ovflw(ADD32_ovflw(Fout2[3].i, Fout2[3].r)), tw);
         C_SUB( Fout2[3] ,  Fout[3] , t );
         C_ADDTO( Fout[3] ,  t );
         Fout += 8;
      }
   }
}

static void kf_bfly4(
                     kiss_fft_cpx * Fout,
                     const size_t fstride,
                     const kiss_fft_state *st,
                     int m,
                     int N,
                     int mm
                    )
{
   int i;

   if (m==1)
   {
      /* Degenerate case where all the twiddles are 1. */
      for (i=0;i<N;i++)
      {
         kiss_fft_cpx scratch0, scratch1;

         C_SUB( scratch0 , *Fout, Fout[2] );
         C_ADDTO(*Fout, Fout[2]);
         C_ADD( scratch1 , Fout[1] , Fout[3] );
         C_SUB( Fout[2], *Fout, scratch1 );
         C_ADDTO( *Fout , scratch1 );
         C_SUB( scratch1 , Fout[1] , Fout[3] );

         Fout[1].r = ADD32_ovflw(scratch0.r, scratch1.i);
         Fout[1].i = SUB32_ovflw(scratch0.i, scratch1.r);
         Fout[3].r = SUB32_ovflw(scratch0.r, scratch1.i);
         Fout[3].i = ADD32_ovflw(scratch0.i, scratch1.r);
         Fout+=4;
      }
   } else {
      int j;
      kiss_fft_cpx scratch[6];
      const kiss_twiddle_cpx *tw1,*tw2,*tw3;
      const int m2=2*m;
      const int m3=3*m;
      kiss_fft_cpx * Fout_beg = Fout;
      for (i=0;i<N;i++)
      {
         Fout = Fout_beg + i*mm;
         tw3 = tw2 = tw1 = st->twiddles;
         /* m is guaranteed to be a multiple of 4. */
         for (j=0;j<m;j++)
         {
            C_MUL(scratch[0],Fout[m] , *tw1 );
            C_MUL(scratch[1],Fout[m2] , *tw2 );
            C_MUL(scratch[2],Fout[m3] , *tw3 );

            C_SUB( scratch[5] , *Fout, scratch[1] );
            C_ADDTO(*Fout, scratch[1]);
            C_ADD( scratch[3] , scratch[0] , scratch[2] );
            C_SUB( scratch[4] , scratch[0] , scratch[2] );
            C_SUB( Fout[m2], *Fout, scratch[3] );
            tw1 += fstride;
            tw2 += fstride*2;
            tw3 += fstride*3;
            C_ADDTO( *Fout , scratch[3] );

            Fout[m].r = ADD32_ovflw(scratch[5].r, scratch[4].i);
            Fout[m].i = SUB32_ovflw(scratch[5].i, scratch[4].r);
            Fout[m3].r = SUB32_ovflw(scratch[5].r, scratch[4].i);
            Fout[m3].i = ADD32_ovflw(scratch[5].i, scratch[4].r);
            ++Fout;
         }
      }
   }
}


#ifndef RADIX_TWO_ONLY

static void kf_bfly3(
                     kiss_fft_cpx * Fout,
                     const size_t fstride,
                     const kiss_fft_state *st,
                     int m,
                     int N,
                     int mm
                    )
{
   int i;
   size_t k;
   const size_t m2 = 2*m;
   const kiss_twiddle_cpx *tw1,*tw2;
   kiss_fft_cpx scratch[5];
   kiss_twiddle_cpx epi3;

   kiss_fft_cpx * Fout_beg = Fout;
#ifdef FIXED_POINT
   /*epi3.r = -16384;*/ /* Unused */
   epi3.i = -28378;
#else
   epi3 = st->twiddles[fstride*m];
#endif
   for (i=0;i<N;i++)
   {
      Fout = Fout_beg + i*mm;
      tw1=tw2=st->twiddles;
      /* For non-custom modes, m is guaranteed to be a multiple of 4. */
      k=m;
      do {

         C_MUL(scratch[1],Fout[m] , *tw1);
         C_MUL(scratch[2],Fout[m2] , *tw2);

         C_ADD(scratch[3],scratch[1],scratch[2]);
         C_SUB(scratch[0],scratch[1],scratch[2]);
         tw1 += fstride;
         tw2 += fstride*2;

         Fout[m].r = SUB32_ovflw(Fout->r, HALF_OF(scratch[3].r));
         Fout[m].i = SUB32_ovflw(Fout->i, HALF_OF(scratch[3].i));

         C_MULBYSCALAR( scratch[0] , epi3.i );

         C_ADDTO(*Fout,scratch[3]);

         Fout[m2].r = ADD32_ovflw(Fout[m].r, scratch[0].i);
         Fout[m2].i = SUB32_ovflw(Fout[m].i, scratch[0].r);

         Fout[m].r = SUB32_ovflw(Fout[m].r, scratch[0].i);
         Fout[m].i = ADD32_ovflw(Fout[m].i, scratch[0].r);

         ++Fout;
      } while(--k);
   }
}


#ifndef OVERRIDE_kf_bfly5
static void kf_bfly5(
                     kiss_fft_cpx * Fout,
                     const size_t fstride,
                     const kiss_fft_state *st,
                     int m,
                     int N,
                     int mm
                    )
{
   kiss_fft_cpx *Fout0,*Fout1,*Fout2,*Fout3,*Fout4;
   int i, u;
   kiss_fft_cpx scratch[13];
   const kiss_twiddle_cpx *tw;
   kiss_twiddle_cpx ya,yb;
   kiss_fft_cpx * Fout_beg = Fout;

#ifdef FIXED_POINT
   ya.r = 10126;
   ya.i = -31164;
   yb.r = -26510;
   yb.i = -19261;
#else
   ya = st->twiddles[fstride*m];
   yb = st->twiddles[fstride*2*m];
#endif
   tw=st->twiddles;

   for (i=0;i<N;i++)
   {
      Fout = Fout_beg + i*mm;
      Fout0=Fout;
      Fout1=Fout0+m;
      Fout2=Fout0+2*m;
      Fout3=Fout0+3*m;
      Fout4=Fout0+4*m;

      /* For non-custom modes, m is guaranteed to be a multiple of 4. */
      for ( u=0; u<m; ++u ) {
         scratch[0] = *Fout0;

         C_MUL(scratch[1] ,*Fout1, tw[u*fstride]);
         C_MUL(scratch[2] ,*Fout2, tw[2*u*fstride]);
         C_MUL(scratch[3] ,*Fout3, tw[3*u*fstride]);
         C_MUL(scratch[4] ,*Fout4, tw[4*u*fstride]);

         C_ADD( scratch[7],scratch[1],scratch[4]);
         C_SUB( scratch[10],scratch[1],scratch[4]);
         C_ADD( scratch[8],scratch[2],scratch[3]);
         C_SUB( scratch[9],scratch[2],scratch[3]);

         Fout0->r = ADD32_ovflw(Fout0->r, ADD32_ovflw(scratch[7].r, scratch[8].r));
         Fout0->i = ADD32_ovflw(Fout0->i, ADD32_ovflw(scratch[7].i, scratch[8].i));

         scratch[5].r = ADD32_ovflw(scratch[0].r, ADD32_ovflw(S_MUL(scratch[7].r,ya.r), S_MUL(scratch[8].r,yb.r)));
         scratch[5].i = ADD32_ovflw(scratch[0].i, ADD32_ovflw(S_MUL(scratch[7].i,ya.r), S_MUL(scratch[8].i,yb.r)));

         scratch[6].r =  ADD32_ovflw(S_MUL(scratch[10].i,ya.i), S_MUL(scratch[9].i,yb.i));
         scratch[6].i = NEG32_ovflw(ADD32_ovflw(S_MUL(scratch[10].r,ya.i), S_MUL(scratch[9].r,yb.i)));

         C_SUB(*Fout1,scratch[5],scratch[6]);
         C_ADD(*Fout4,scratch[5],scratch[6]);

         scratch[11].r = ADD32_ovflw(scratch[0].r, ADD32_ovflw(S_MUL(scratch[7].r,yb.r), S_MUL(scratch[8].r,ya.r)));
         scratch[11].i = ADD32_ovflw(scratch[0].i, ADD32_ovflw(S_MUL(scratch[7].i,yb.r), S_MUL(scratch[8].i,ya.r)));
         scratch[12].r = SUB32_ovflw(S_MUL(scratch[9].i,ya.i), S_MUL(scratch[10].i,yb.i));
         scratch[12].i = SUB32_ovflw(S_MUL(scratch[10].r,yb.i), S_MUL(scratch[9].r,ya.i));

         C_ADD(*Fout2,scratch[11],scratch[12]);
         C_SUB(*Fout3,scratch[11],scratch[12]);

         ++Fout0;++Fout1;++Fout2;++Fout3;++Fout4;
      }
   }
}
#endif /* OVERRIDE_kf_bfly5 */


#endif


#ifdef CUSTOM_MODES

static
void compute_bitrev_table(
         int Fout,
         opus_int32 *f,
         const size_t fstride,
         int in_stride,
         opus_int16 * factors,
         const kiss_fft_state *st
            )
{
   const int p=*factors++; /* the radix  */
   const int m=*factors++; /* stage's fft length/p */

    /*printf ("fft %d %d %d %d %d %d\n", p*m, m, p, s2, fstride*in_stride, N);*/
   if (m==1)
   {
      int j;
      for (j=0;j<p;j++)
      {
         *f = Fout+j;
         f += fstride*in_stride;
      }
   } else {
      int j;
      for (j=0;j<p;j++)
      {
         compute_bitrev_table( Fout , f, fstride*p, in_stride, factors,st);
         f += fstride*in_stride;
         Fout += m;
      }
   }
}

/*  facbuf is populated by p1,m1,p2,m2, ...
    where
    p[i] * m[i] = m[i-1]
    m0 = n                  */
static
int kf_factor(int n,opus_int16 * facbuf)
{
    int p=4;
    int i;
    int stages=0;
    int nbak = n;

    /*factor out powers of 4, powers of 2, then any remaining primes */
    do {
        while (n % p) {
            switch (p) {
                case 4: p = 2; break;
                case 2: p = 3; break;
                default: p += 2; break;
            }
            if (p>32000 || (opus_int32)p*(opus_int32)p > n)
                p = n;          /* no more factors, skip to end */
        }
        n /= p;
#ifdef RADIX_TWO_ONLY
        if (p!=2 && p != 4)
#else
        if (p>5)
#endif
        {
           return 0;
        }
        facbuf[2*stages] = p;
        if (p==2 && stages > 1)
        {
           facbuf[2*stages] = 4;
           facbuf[2] = 2;
        }
        stages++;
    } while (n > 1);
    n = nbak;
    /* Reverse the order to get the radix 4 at the end, so we can use the
       fast degenerate case. It turns out that reversing the order also
       improves the noise behaviour. */
    for (i=0;i<stages/2;i++)
    {
       int tmp;
       tmp = facbuf[2*i];
       facbuf[2*i] = facbuf[2*(stages-i-1)];
       facbuf[2*(stages-i-1)] = tmp;
    }
    for (i=0;i<stages;i++)
    {
        n /= facbuf[2*i];
        facbuf[2*i+1] = n;
    }
    return 1;
}

static void compute_twiddles(kiss_twiddle_cpx *twiddles, int nfft)
{
   int i;
#ifdef FIXED_POINT
   for (i=0;i<nfft;++i) {
      opus_val32 phase = -i;
      kf_cexp2(twiddles+i, DIV32(SHL32(phase,17),nfft));
   }
#else
   for (i=0;i<nfft;++i) {
      const double pi=3.14159265358979323846264338327;
      double phase = ( -2*pi /nfft ) * i;
      kf_cexp(twiddles+i, phase );
   }
#endif
}

int rnn_fft_alloc_arch_c(kiss_fft_state *st) {
   (void)st;
   return 0;
}

/*
 *
 * Allocates all necessary storage space for the fft and ifft.
 * The return value is a contiguous block of memory.  As such,
 * It can be freed with free().
 * */
kiss_fft_state *rnn_fft_alloc_twiddles(int nfft,void * mem,size_t * lenmem,
                                        const kiss_fft_state *base, int arch)
{
    kiss_fft_state *st=NULL;
    size_t memneeded = sizeof(struct kiss_fft_state); /* twiddle factors*/

    if ( lenmem==NULL ) {
        st = ( kiss_fft_state*)KISS_FFT_MALLOC( memneeded );
    }else{
        if (mem != NULL && *lenmem >= memneeded)
            st = (kiss_fft_state*)mem;
        *lenmem = memneeded;
    }
    if (st) {
        opus_int32 *bitrev;
        kiss_twiddle_cpx *twiddles;

        st->nfft=nfft;
#ifdef FIXED_POINT
        st->scale_shift = celt_ilog2(st->nfft);
        if (st->nfft == 1<<st->scale_shift)
           st->scale = Q15ONE;
        else
           st->scale = (1073741824+st->nfft/2)/st->nfft>>(15-st->scale_shift);
#else
        st->scale = 1.f/nfft;
#endif
        if (base != NULL)
        {
           st->twiddles = base->twiddles;
           st->shift = 0;
           while (st->shift < 32 && nfft<<st->shift != base->nfft)
              st->shift++;
           if (st->shift>=32)
              goto fail;
        } else {
           st->twiddles = twiddles = (kiss_twiddle_cpx*)KISS_FFT_MALLOC(sizeof(kiss_twiddle_cpx)*nfft);
           compute_twiddles(twiddles, nfft);
           st->shift = -1;
        }
        if (!kf_factor(nfft,st->factors))
        {
           goto fail;
        }

        /* bitrev */
        st->bitrev = bitrev = (opus_int32*)KISS_FFT_MALLOC(sizeof(opus_int32)*nfft);
        if (st->bitrev==NULL)
            goto fail;
        compute_bitrev_table(0, bitrev, 1,1, st->factors,st);

        /* Initialize architecture specific fft parameters */
        if (rnn_fft_alloc_arch(st, arch))
            goto fail;
    }
    return st;
fail:
    rnn_fft_free(st, arch);
    return NULL;
}

kiss_fft_state *rnn_fft_alloc(int nfft,void * mem,size_t * lenmem, int arch)
{
   return rnn_fft_alloc_twiddles(nfft, mem, lenmem, NULL, arch);
}

void rnn_fft_free_arch_c(kiss_fft_state *st) {
   (void)st;
}

void rnn_fft_free(const kiss_fft_state *cfg, int arch)
{
   if (cfg)
   {
      rnn_fft_free_arch((kiss_fft_state *)cfg, arch);
      opus_free((opus_int32*)cfg->bitrev);
      if (cfg->shift < 0)
         opus_free((kiss_twiddle_cpx*)cfg->twiddles);
      opus_free((kiss_fft_state*)cfg);
   }
}

#endif /* CUSTOM_MODES */

void rnn_fft_impl(const kiss_fft_state *st,kiss_fft_cpx *fout)
{
    int m2, m;
    int p;
    int L;
    int fstride[MAXFACTORS];
    int i;
    int shift;

    /* st->shift can be -1 */
    shift = st->shift>0 ? st->shift : 0;

    fstride[0] = 1;
    L=0;
    do {
       p = st->factors[2*L];
       m = st->factors[2*L+1];
       fstride[L+1] = fstride[L]*p;
       L++;
    } while(m!=1);
    m = st->factors[2*L-1];
    for (i=L-1;i>=0;i--)
    {
       if (i!=0)
          m2 = st->factors[2*i-1];
       else
          m2 = 1;
       switch (st->factors[2*i])
       {
       case 2:
          kf_bfly2(fout, m, fstride[i]);
          break;
       case 4:
          kf_bfly4(fout,fstride[i]<<shift,st,m, fstride[i], m2);
          break;
 #ifndef RADIX_TWO_ONLY
       case 3:
          kf_bfly3(fout,fstride[i]<<shift,st,m, fstride[i], m2);
          break;
       case 5:
          kf_bfly5(fout,fstride[i]<<shift,st,m, fstride[i], m2);
          break;
 #endif
       }
       m = m2;
    }
}

#if !defined(FIXED_POINT) && !defined(USE_SIMD)
static void rnn_fft_960_soa(const kiss_fft_state *st, const kiss_fft_cpx *fin, kiss_fft_cpx *fout)
{
   float xr[960];
   float xi[960];
   float twbuf[48];
   const opus_int32 *bitrev = st->bitrev;
   const kiss_twiddle_cpx *tw = st->twiddles;
   const float scale = st->scale;
   int i, j;

   /* Bit-reverse and scale input into split real/imag buffers */
   for (i = 0; i < 960; i++)
   {
      int k = bitrev[i];
      xr[k] = scale * fin[i].r;
      xi[k] = scale * fin[i].i;
   }

   /* Stage 1: radix-4, m=1, N=240 (all twiddles = 1) */
   for (i = 0; i < 960; i += 4)
   {
      float f0r = xr[i],     f0i = xi[i];
      float f1r = xr[i + 1], f1i = xi[i + 1];
      float f2r = xr[i + 2], f2i = xi[i + 2];
      float f3r = xr[i + 3], f3i = xi[i + 3];
      float s0r = f0r - f2r, s0i = f0i - f2i;
      float a0r = f0r + f2r, a0i = f0i + f2i;
      float s1ar = f1r + f3r, s1ai = f1i + f3i;
      float s1sr = f1r - f3r, s1si = f1i - f3i;
      xr[i]     = a0r + s1ar;
      xi[i]     = a0i + s1ai;
      xr[i + 2] = a0r - s1ar;
      xi[i + 2] = a0i - s1ai;
      xr[i + 1] = s0r + s1si;
      xi[i + 1] = s0i - s1sr;
      xr[i + 3] = s0r - s1si;
      xi[i + 3] = s0i + s1sr;
   }

   /* Stage 2: radix-4, m=4, N=60, fstride=60, mm=16 */
   {
      float *tw1r = twbuf,      *tw1i = twbuf + 4;
      float *tw2r = twbuf + 8,  *tw2i = twbuf + 12;
      float *tw3r = twbuf + 16, *tw3i = twbuf + 20;
      for (j = 0; j < 4; j++)
      {
         tw1r[j] = tw[j * 60].r;  tw1i[j] = tw[j * 60].i;
         tw2r[j] = tw[j * 120].r; tw2i[j] = tw[j * 120].i;
         tw3r[j] = tw[j * 180].r; tw3i[j] = tw[j * 180].i;
      }
      for (i = 0; i < 960; i += 16)
      {
         float *r0 = xr + i,      *i0 = xi + i;
         float *r1 = xr + i + 4,  *i1 = xi + i + 4;
         float *r2 = xr + i + 8,  *i2 = xi + i + 8;
         float *r3 = xr + i + 12, *i3 = xi + i + 12;
         for (j = 0; j < 4; j++)
         {
            float s0r = r1[j] * tw1r[j] - i1[j] * tw1i[j];
            float s0i = r1[j] * tw1i[j] + i1[j] * tw1r[j];
            float s1r = r2[j] * tw2r[j] - i2[j] * tw2i[j];
            float s1i = r2[j] * tw2i[j] + i2[j] * tw2r[j];
            float s2r = r3[j] * tw3r[j] - i3[j] * tw3i[j];
            float s2i = r3[j] * tw3i[j] + i3[j] * tw3r[j];
            float s5r = r0[j] - s1r, s5i = i0[j] - s1i;
            float f0r = r0[j] + s1r, f0i = i0[j] + s1i;
            float s3r = s0r + s2r,   s3i = s0i + s2i;
            float s4r = s0r - s2r,   s4i = s0i - s2i;
            r0[j] = f0r + s3r; i0[j] = f0i + s3i;
            r2[j] = f0r - s3r; i2[j] = f0i - s3i;
            r1[j] = s5r + s4i; i1[j] = s5i - s4r;
            r3[j] = s5r - s4i; i3[j] = s5i + s4r;
         }
      }
   }

   /* Stage 3: radix-4, m=16, N=15, fstride=15, mm=64 (tiled by 8 to reuse twbuf) */
   {
      float *tw1r = twbuf,      *tw1i = twbuf + 8;
      float *tw2r = twbuf + 16, *tw2i = twbuf + 24;
      float *tw3r = twbuf + 32, *tw3i = twbuf + 40;
      int tile;
      for (tile = 0; tile < 16; tile += 8)
      {
         for (j = 0; j < 8; j++)
         {
            int idx = tile + j;
            tw1r[j] = tw[idx * 15].r; tw1i[j] = tw[idx * 15].i;
            tw2r[j] = tw[idx * 30].r; tw2i[j] = tw[idx * 30].i;
            tw3r[j] = tw[idx * 45].r; tw3i[j] = tw[idx * 45].i;
         }
         for (i = 0; i < 960; i += 64)
         {
            float *r0 = xr + i + tile,      *i0 = xi + i + tile;
            float *r1 = xr + i + 16 + tile, *i1 = xi + i + 16 + tile;
            float *r2 = xr + i + 32 + tile, *i2 = xi + i + 32 + tile;
            float *r3 = xr + i + 48 + tile, *i3 = xi + i + 48 + tile;
            for (j = 0; j < 8; j++)
            {
               float s0r = r1[j] * tw1r[j] - i1[j] * tw1i[j];
               float s0i = r1[j] * tw1i[j] + i1[j] * tw1r[j];
               float s1r = r2[j] * tw2r[j] - i2[j] * tw2i[j];
               float s1i = r2[j] * tw2i[j] + i2[j] * tw2r[j];
               float s2r = r3[j] * tw3r[j] - i3[j] * tw3i[j];
               float s2i = r3[j] * tw3i[j] + i3[j] * tw3r[j];
               float s5r = r0[j] - s1r, s5i = i0[j] - s1i;
               float f0r = r0[j] + s1r, f0i = i0[j] + s1i;
               float s3r = s0r + s2r,   s3i = s0i + s2i;
               float s4r = s0r - s2r,   s4i = s0i - s2i;
               r0[j] = f0r + s3r; i0[j] = f0i + s3i;
               r2[j] = f0r - s3r; i2[j] = f0i - s3i;
               r1[j] = s5r + s4i; i1[j] = s5i - s4r;
               r3[j] = s5r - s4i; i3[j] = s5i + s4r;
            }
         }
      }
   }

   /* Stage 4: radix-3, m=64, N=5, fstride=5, mm=192 (tiled by 8 to reuse twbuf) */
   {
      const float epi3i = tw[5 * 64].i;
      float *tw1r = twbuf,      *tw1i = twbuf + 8;
      float *tw2r = twbuf + 16, *tw2i = twbuf + 24;
      int tile;
      for (tile = 0; tile < 64; tile += 8)
      {
         for (j = 0; j < 8; j++)
         {
            int idx = tile + j;
            tw1r[j] = tw[idx * 5].r;  tw1i[j] = tw[idx * 5].i;
            tw2r[j] = tw[idx * 10].r; tw2i[j] = tw[idx * 10].i;
         }
         for (i = 0; i < 960; i += 192)
         {
            float *r0 = xr + i + tile,       *i0 = xi + i + tile;
            float *r1 = xr + i + 64 + tile,  *i1 = xi + i + 64 + tile;
            float *r2 = xr + i + 128 + tile, *i2 = xi + i + 128 + tile;
            for (j = 0; j < 8; j++)
            {
               float s1r = r1[j] * tw1r[j] - i1[j] * tw1i[j];
               float s1i = r1[j] * tw1i[j] + i1[j] * tw1r[j];
               float s2r = r2[j] * tw2r[j] - i2[j] * tw2i[j];
               float s2i = r2[j] * tw2i[j] + i2[j] * tw2r[j];
               float s3r = s1r + s2r, s3i = s1i + s2i;
               float s0r = (s1r - s2r) * epi3i;
               float s0i = (s1i - s2i) * epi3i;
               float mr = r0[j] - s3r * 0.5f;
               float mi = i0[j] - s3i * 0.5f;
               r0[j] = r0[j] + s3r;
               i0[j] = i0[j] + s3i;
               r2[j] = mr + s0i;
               i2[j] = mi - s0r;
               r1[j] = mr - s0i;
               i1[j] = mi + s0r;
            }
         }
      }
   }

   /* Stage 5: radix-5, m=192, N=1, fstride=1 (tiled by 4 to reuse twbuf) */
   {
      const float yar = tw[192].r, yai = tw[192].i;
      const float ybr = tw[384].r, ybi = tw[384].i;
      float *tw1r = twbuf,      *tw1i = twbuf + 4;
      float *tw2r = twbuf + 8,  *tw2i = twbuf + 12;
      float *tw3r = twbuf + 16, *tw3i = twbuf + 20;
      float *tw4r = twbuf + 24, *tw4i = twbuf + 28;
      int tile;
      for (tile = 0; tile < 192; tile += 4)
      {
         float *r0 = xr + tile,       *i0 = xi + tile;
         float *r1 = xr + 192 + tile, *i1 = xi + 192 + tile;
         float *r2 = xr + 384 + tile, *i2 = xi + 384 + tile;
         float *r3 = xr + 576 + tile, *i3 = xi + 576 + tile;
         float *r4 = xr + 768 + tile, *i4 = xi + 768 + tile;
         for (j = 0; j < 4; j++)
         {
            int u = tile + j;
            tw1r[j] = tw[u].r;     tw1i[j] = tw[u].i;
            tw2r[j] = tw[2 * u].r; tw2i[j] = tw[2 * u].i;
            tw3r[j] = tw[3 * u].r; tw3i[j] = tw[3 * u].i;
            tw4r[j] = tw[4 * u].r; tw4i[j] = tw[4 * u].i;
         }
         for (j = 0; j < 4; j++)
         {
            float s0r = r0[j], s0i = i0[j];
            float s1r = r1[j] * tw1r[j] - i1[j] * tw1i[j];
            float s1i = r1[j] * tw1i[j] + i1[j] * tw1r[j];
            float s2r = r2[j] * tw2r[j] - i2[j] * tw2i[j];
            float s2i = r2[j] * tw2i[j] + i2[j] * tw2r[j];
            float s3r = r3[j] * tw3r[j] - i3[j] * tw3i[j];
            float s3i = r3[j] * tw3i[j] + i3[j] * tw3r[j];
            float s4r = r4[j] * tw4r[j] - i4[j] * tw4i[j];
            float s4i = r4[j] * tw4i[j] + i4[j] * tw4r[j];
            float s7r = s1r + s4r, s7i = s1i + s4i;
            float s10r = s1r - s4r, s10i = s1i - s4i;
            float s8r = s2r + s3r, s8i = s2i + s3i;
            float s9r = s2r - s3r, s9i = s2i - s3i;
            float s5r = s0r + (s7r * yar + s8r * ybr);
            float s5i = s0i + (s7i * yar + s8i * ybr);
            float s6r = s10i * yai + s9i * ybi;
            float s6i = -(s10r * yai + s9r * ybi);
            float s11r = s0r + (s7r * ybr + s8r * yar);
            float s11i = s0i + (s7i * ybr + s8i * yar);
            float s12r = s9i * yai - s10i * ybi;
            float s12i = s10r * ybi - s9r * yai;
            r0[j] = s0r + (s7r + s8r);
            i0[j] = s0i + (s7i + s8i);
            r1[j] = s5r - s6r;
            i1[j] = s5i - s6i;
            r4[j] = s5r + s6r;
            i4[j] = s5i + s6i;
            r2[j] = s11r + s12r;
            i2[j] = s11i + s12i;
            r3[j] = s11r - s12r;
            i3[j] = s11i - s12i;
         }
      }
   }

   for (i = 0; i < 960; i++)
   {
      fout[i].r = xr[i];
      fout[i].i = xi[i];
   }
}
#endif

void rnn_fft_c(const kiss_fft_state *st,const kiss_fft_cpx *fin,kiss_fft_cpx *fout)
{
   int i;
   opus_val16 scale;
#ifdef FIXED_POINT
   /* Allows us to scale with MULT16_32_Q16(), which is faster than
      MULT16_32_Q15() on ARM. */
   int scale_shift = st->scale_shift-1;
#endif
   celt_assert2 (fin != fout, "In-place FFT not supported");
#if !defined(FIXED_POINT) && !defined(USE_SIMD)
   if (st->nfft == 960 && st->shift <= 0
       && st->factors[0] == 5 && st->factors[1] == 192
       && st->factors[2] == 3 && st->factors[3] == 64
       && st->factors[4] == 4 && st->factors[5] == 16
       && st->factors[6] == 4 && st->factors[7] == 4
       && st->factors[8] == 4 && st->factors[9] == 1)
   {
      rnn_fft_960_soa(st, fin, fout);
      return;
   }
#endif
   scale = st->scale;

   /* Bit-reverse the input */
   for (i=0;i<st->nfft;i++)
   {
      kiss_fft_cpx x = fin[i];
      fout[st->bitrev[i]].r = SHR32(MULT16_32_Q16(scale, x.r), scale_shift);
      fout[st->bitrev[i]].i = SHR32(MULT16_32_Q16(scale, x.i), scale_shift);
   }
   rnn_fft_impl(st, fout);
}


void rnn_ifft_c(const kiss_fft_state *st,const kiss_fft_cpx *fin,kiss_fft_cpx *fout)
{
   int i;
   celt_assert2 (fin != fout, "In-place FFT not supported");
   /* Bit-reverse the input */
   for (i=0;i<st->nfft;i++)
      fout[st->bitrev[i]] = fin[i];
   for (i=0;i<st->nfft;i++)
      fout[i].i = -fout[i].i;
   rnn_fft_impl(st, fout);
   for (i=0;i<st->nfft;i++)
      fout[i].i = -fout[i].i;
}
