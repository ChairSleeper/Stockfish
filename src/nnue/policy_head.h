/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Stockfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#ifndef POLICY_HEAD_H_INCLUDED
#define POLICY_HEAD_H_INCLUDED

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>

#if defined(USE_NEON)
    #include <arm_neon.h>
#elif defined(USE_AVX2) || defined(USE_AVX512)
    #include <immintrin.h>
#endif

#include "../bitboard.h"
#include "../types.h"
#include "nnue_common.h"

namespace Stockfish::Eval::NNUE {

struct PolicyEval {
    alignas(64) float fromBias[64];
    alignas(64) float toBias[64];
    alignas(64) float gate[16];
    bool valid = false;
};

class PolicyHead {
   public:
    static constexpr u32 Magic   = 0x56504653u;
    static constexpr u32 Version = 1;
    static constexpr int L1Dim   = 1024;
    static constexpr int Chunks  = L1Dim / 4;
    static constexpr int Hidden  = 32;
    static constexpr int Rank    = 16;

    bool is_loaded() const noexcept { return loaded; }

    bool load_from_memory(const u8* data, usize size) {
        loaded = false;
        if (!data)
            return false;

        usize off  = 0;
        auto  read = [&](void* dst, usize bytes) -> bool {
            if (off + bytes > size)
                return false;
            std::memcpy(dst, data + off, bytes);
            off += bytes;
            return true;
        };

        u32 magic = 0, version = 0, l1 = 0, hid = 0, rank = 0;
        if (!read(&magic, sizeof(magic)) || !read(&version, sizeof(version))
            || !read(&l1, sizeof(l1)) || !read(&hid, sizeof(hid)) || !read(&rank, sizeof(rank)))
            return false;

        if (magic != Magic || version != Version || l1 != L1Dim || hid != Hidden || rank != Rank)
            return false;

        if (!read(&w1Scale, sizeof(w1Scale)))
            return false;

        std::array<i8, Hidden * L1Dim> w1Raw{};
        if (!read(w1Raw.data(), w1Raw.size()))
            return false;
        for (int o = 0; o < Hidden; ++o)
            for (int c = 0; c < Chunks; ++c)
                for (int b = 0; b < 4; ++b)
                    w1[c][o][b] = w1Raw[o * L1Dim + c * 4 + b];

        if (!read(b1.data(), b1.size() * sizeof(float))
            || !read(wFrom.data(), wFrom.size() * sizeof(float))
            || !read(bFrom.data(), bFrom.size() * sizeof(float))
            || !read(wTo.data(), wTo.size() * sizeof(float))
            || !read(bTo.data(), bTo.size() * sizeof(float))
            || !read(wGate.data(), wGate.size() * sizeof(float))
            || !read(bGate.data(), bGate.size() * sizeof(float))
            || !read(uFrom.data(), uFrom.size() * sizeof(float))
            || !read(vTo.data(), vTo.size() * sizeof(float)))
            return false;

        loaded = true;
        return true;
    }

    void evaluate(const TransformedFeatureType* ftOut,
                  PolicyEval&                   out,
                  u64                           fromMask = ~0ULL,
                  u64                           toMask   = ~0ULL) const {
        if (!loaded)
            return;

        alignas(64) i32 acc[Hidden] = {};
        const u32*      in32        = reinterpret_cast<const u32*>(ftOut);

#if defined(USE_AVX512)
        __m512i       vacc[Hidden / 16];
        const __m512i ones = _mm512_set1_epi16(1);
        for (int k = 0; k < Hidden / 16; ++k)
            vacc[k] = _mm512_setzero_si512();

        for (int c = 0; c < Chunks; ++c)
        {
            const u32 v = in32[c];
            if (!v)
                continue;
            const __m512i inVec = _mm512_set1_epi32(i32(v));
            const i8*     wPtr  = &w1[c][0][0];
            for (int k = 0; k < Hidden / 16; ++k)
            {
                const __m512i wVec =
                  _mm512_load_si512(reinterpret_cast<const __m512i*>(wPtr + k * 64));
    #if defined(USE_VNNI)
                vacc[k] = _mm512_dpbusd_epi32(vacc[k], inVec, wVec);
    #else
                const __m512i prod = _mm512_maddubs_epi16(inVec, wVec);
                vacc[k]            = _mm512_add_epi32(vacc[k], _mm512_madd_epi16(prod, ones));
    #endif
            }
        }
        for (int k = 0; k < Hidden / 16; ++k)
            _mm512_store_si512(reinterpret_cast<__m512i*>(&acc[k * 16]), vacc[k]);

#elif defined(USE_AVX2)
        __m256i       vacc[Hidden / 8];
        const __m256i ones = _mm256_set1_epi16(1);
        for (int k = 0; k < Hidden / 8; ++k)
            vacc[k] = _mm256_setzero_si256();

        for (int c = 0; c < Chunks; ++c)
        {
            const u32 v = in32[c];
            if (!v)
                continue;
            const __m256i inVec = _mm256_set1_epi32(i32(v));
            const i8*     wPtr  = &w1[c][0][0];
            for (int k = 0; k < Hidden / 8; ++k)
            {
                const __m256i wVec =
                  _mm256_load_si256(reinterpret_cast<const __m256i*>(wPtr + k * 32));
    #if defined(USE_AVXVNNI)
                vacc[k] = _mm256_dpbusd_epi32(vacc[k], inVec, wVec);
    #else
                const __m256i prod = _mm256_maddubs_epi16(inVec, wVec);
                vacc[k]            = _mm256_add_epi32(vacc[k], _mm256_madd_epi16(prod, ones));
    #endif
            }
        }
        for (int k = 0; k < Hidden / 8; ++k)
            _mm256_store_si256(reinterpret_cast<__m256i*>(&acc[k * 8]), vacc[k]);

#elif defined(USE_NEON_DOTPROD)
        int32x4_t vacc[Hidden / 4];
        for (int k = 0; k < Hidden / 4; ++k)
            vacc[k] = vdupq_n_s32(0);

        for (int c = 0; c < Chunks; ++c)
        {
            const u32 v = in32[c];
            if (!v)
                continue;
            const int8x16_t inVec = vreinterpretq_s8_u32(vdupq_n_u32(v));
            const i8*       wPtr  = &w1[c][0][0];
            for (int k = 0; k < Hidden / 4; ++k)
                vacc[k] = vdotq_s32(vacc[k], inVec, vld1q_s8(wPtr + k * 16));
        }
        for (int k = 0; k < Hidden / 4; ++k)
            vst1q_s32(&acc[k * 4], vacc[k]);

#else
        for (int c = 0; c < Chunks; ++c)
        {
            const u32 v = in32[c];
            if (!v)
                continue;
            const i32 x0 = ftOut[c * 4 + 0];
            const i32 x1 = ftOut[c * 4 + 1];
            const i32 x2 = ftOut[c * 4 + 2];
            const i32 x3 = ftOut[c * 4 + 3];
            for (int o = 0; o < Hidden; ++o)
            {
                const i8* w = w1[c][o];
                acc[o] += x0 * w[0] + x1 * w[1] + x2 * w[2] + x3 * w[3];
            }
        }
#endif

        alignas(64) float h[Hidden];
        for (int o = 0; o < Hidden; ++o)
        {
            const float val = b1[o] + w1Scale * float(acc[o]);
            h[o]            = val > 0.0f ? val : 0.0f;
        }

        auto dot = [&](const float* wRow, float bias) -> float {
#if defined(USE_AVX512)
            __m512 s0 = _mm512_mul_ps(_mm512_loadu_ps(wRow), _mm512_load_ps(h));
            __m512 s1 = _mm512_mul_ps(_mm512_loadu_ps(wRow + 16), _mm512_load_ps(h + 16));
            return bias + _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
#elif defined(USE_AVX2)
            __m256 sum0 = _mm256_setzero_ps();
            __m256 sum1 = _mm256_setzero_ps();
            for (int i = 0; i < Hidden; i += 16)
            {
                sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(wRow + i), _mm256_load_ps(h + i), sum0);
                sum1 =
                  _mm256_fmadd_ps(_mm256_loadu_ps(wRow + i + 8), _mm256_load_ps(h + i + 8), sum1);
            }
            const __m256 s256 = _mm256_add_ps(sum0, sum1);
            __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(s256), _mm256_extractf128_ps(s256, 1));
            s128        = _mm_hadd_ps(s128, s128);
            s128        = _mm_hadd_ps(s128, s128);
            return bias + _mm_cvtss_f32(s128);
#elif defined(USE_NEON)
            float32x4_t sum0 = vdupq_n_f32(0.0f);
            float32x4_t sum1 = vdupq_n_f32(0.0f);
            for (int i = 0; i < Hidden; i += 8)
            {
                sum0 = vfmaq_f32(sum0, vld1q_f32(wRow + i), vld1q_f32(h + i));
                sum1 = vfmaq_f32(sum1, vld1q_f32(wRow + i + 4), vld1q_f32(h + i + 4));
            }
            return bias + vaddvq_f32(vaddq_f32(sum0, sum1));
#else
            float s = bias;
            for (int i = 0; i < Hidden; ++i)
                s += wRow[i] * h[i];
            return s;
#endif
        };

        for (u64 m = fromMask; m;)
        {
            const int sq     = int(pop_lsb(m));
            out.fromBias[sq] = dot(&wFrom[sq * Hidden], bFrom[sq]);
        }
        for (u64 m = toMask; m;)
        {
            const int sq   = int(pop_lsb(m));
            out.toBias[sq] = dot(&wTo[sq * Hidden], bTo[sq]);
        }
        for (int k = 0; k < Rank; ++k)
            out.gate[k] = dot(&wGate[k * Hidden], bGate[k]);

        out.valid = true;
    }

    float score_move(const PolicyEval& pe, Move m, Color us) const noexcept {
        const int    flip = (us == BLACK) ? 56 : 0;
        const int    f    = int(m.from_sq()) ^ flip;
        const int    t    = int(m.to_sq()) ^ flip;
        float        s    = pe.fromBias[f] + pe.toBias[t];
        const float* u    = &uFrom[f * Rank];
        const float* v    = &vTo[t * Rank];
#if defined(USE_AVX512)
        const __m512 uv = _mm512_mul_ps(_mm512_loadu_ps(u), _mm512_loadu_ps(v));
        s += _mm512_reduce_add_ps(_mm512_mul_ps(_mm512_load_ps(pe.gate), uv));
#elif defined(USE_AVX2)
        const __m256 uv0  = _mm256_mul_ps(_mm256_loadu_ps(u), _mm256_loadu_ps(v));
        const __m256 uv1  = _mm256_mul_ps(_mm256_loadu_ps(u + 8), _mm256_loadu_ps(v + 8));
        const __m256 s256 = _mm256_fmadd_ps(_mm256_load_ps(pe.gate + 8), uv1,
                                            _mm256_mul_ps(_mm256_load_ps(pe.gate), uv0));
        __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(s256), _mm256_extractf128_ps(s256, 1));
        s128        = _mm_hadd_ps(s128, s128);
        s128        = _mm_hadd_ps(s128, s128);
        s += _mm_cvtss_f32(s128);
#elif defined(USE_NEON)
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (int k = 0; k < Rank; k += 4)
            acc =
              vfmaq_f32(acc, vld1q_f32(pe.gate + k), vmulq_f32(vld1q_f32(u + k), vld1q_f32(v + k)));
        s += vaddvq_f32(acc);
#else
        for (int k = 0; k < Rank; ++k)
            s += pe.gate[k] * u[k] * v[k];
#endif
        return s;
    }

   private:
    bool  loaded  = false;
    float w1Scale = 0.0f;

    alignas(64) i8 w1[Chunks][Hidden][4]{};
    alignas(64) std::array<float, Hidden> b1{};
    alignas(64) std::array<float, 64 * Hidden> wFrom{};
    alignas(64) std::array<float, 64> bFrom{};
    alignas(64) std::array<float, 64 * Hidden> wTo{};
    alignas(64) std::array<float, 64> bTo{};
    alignas(64) std::array<float, Rank * Hidden> wGate{};
    alignas(64) std::array<float, Rank> bGate{};
    alignas(64) std::array<float, 64 * Rank> uFrom{};
    alignas(64) std::array<float, 64 * Rank> vTo{};
};

}  // namespace Stockfish::Eval::NNUE

#endif
