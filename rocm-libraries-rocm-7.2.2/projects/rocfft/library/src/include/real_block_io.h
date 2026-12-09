#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>
#include <utility>

enum class RealBlockRole
{
    None                = 0,
    FoldedPackedColumns = 4,
    PackedInverseRows   = 5,
    LocalPostColumns    = 6,
    FoldedSpectrumRows  = 7,
    TransposeInput      = 8,
    TransposeMiddle     = 9,
    TransposeOutput      = 10,
    PackedOddInverseRows = 11,
    OddTransposeInput    = 12,
    OddTransposeMiddle   = 13,
    OddTransposeOutput   = 14,
    OddTransposePre      = 15,
};

enum class RealBlockLoad
{
    Registers,
    LDS,
};

// One geometry shared by planning, physical buffer views and code generation.
// N = 2 * columns * rows.
struct RealBlockIO
{
    RealBlockRole role    = RealBlockRole::None;
    RealBlockLoad load    = RealBlockLoad::Registers;
    size_t        n       = 0;
    size_t        columns = 0;
    size_t        rows    = 0;

    bool IsPackedInverseRows() const
    {
        return role == RealBlockRole::PackedInverseRows || role == RealBlockRole::PackedOddInverseRows;
    }
    bool IsCCLocal() const
    {
        return role == RealBlockRole::FoldedPackedColumns
               || IsPackedInverseRows()
               || role == RealBlockRole::LocalPostColumns
               || role == RealBlockRole::FoldedSpectrumRows;
    }
    bool IsTRTRT() const
    {
        return role == RealBlockRole::TransposeInput
               || role == RealBlockRole::TransposeMiddle
               || role == RealBlockRole::TransposeOutput;
    }
    bool IsTRTRTOdd() const
    {
        return role == RealBlockRole::OddTransposeInput
               || role == RealBlockRole::OddTransposeMiddle
               || role == RealBlockRole::OddTransposeOutput
               || role == RealBlockRole::OddTransposePre;
    }
    bool IsAnyTRTRT() const
    {
        return IsTRTRT() || IsTRTRTOdd();
    }
    size_t OddHalfL() const
    {
        return (columns + 1) / 2;
    }
    size_t OddPairsR() const
    {
        return (rows + 1) / 2;
    }
    std::pair<size_t, size_t> OddTransposeGridDims(int direction) const
    {
        auto div_up = [](size_t a, size_t b) { return (a + b - 1) / b; };
        if(role == RealBlockRole::OddTransposePre)
        {
            if(direction == -1)
                return {div_up(OddPairsR(), 16), div_up(columns, 32)};
            return {div_up(OddHalfL(), 32), div_up(rows, 32)};
        }
        if(role == RealBlockRole::OddTransposeMiddle)
        {
            if(direction == -1)
                return {div_up(OddHalfL(), 32), div_up(OddPairsR(), 16)};
            return {div_up(rows, 32), div_up(OddHalfL(), 32)};
        }
        if(role == RealBlockRole::OddTransposeOutput)
        {
            if(direction == -1)
                return {div_up(rows, 32), div_up(OddHalfL(), 32)};
            return {div_up(columns, 32), div_up(OddPairsR(), 16)};
        }
        return {1, 1};
    }
    bool IsInputBoundary() const
    {
        return role == RealBlockRole::FoldedPackedColumns
               || role == RealBlockRole::LocalPostColumns
               || role == RealBlockRole::TransposeInput
               || role == RealBlockRole::OddTransposeInput
               || role == RealBlockRole::OddTransposePre;
    }
    bool IsOutputBoundary() const
    {
        return IsPackedInverseRows() || role == RealBlockRole::FoldedSpectrumRows
               || role == RealBlockRole::TransposeOutput
               || role == RealBlockRole::OddTransposeOutput;
    }
    bool HasBoundaryLargePhase() const
    {
        return role == RealBlockRole::FoldedSpectrumRows;
    }
    size_t SmallPhaseLength(int direction) const
    {
        if(role == RealBlockRole::TransposeInput)
            return direction == 1 ? columns : 0;
        if(role == RealBlockRole::TransposeMiddle)
            return direction == -1 ? columns : rows;
        if(role == RealBlockRole::TransposeOutput)
            return direction == -1 ? rows : 0;
        if(role == RealBlockRole::LocalPostColumns)
            return columns;
        if(role == RealBlockRole::PackedInverseRows || role == RealBlockRole::FoldedSpectrumRows)
            return rows;
        return 0;
    }
    std::pair<size_t, size_t> TransposeDomain(int direction) const
    {
        if(role == RealBlockRole::TransposeMiddle)
            return direction == -1 ? std::make_pair(columns / 2 + 1, rows)
                                   : std::make_pair(columns, rows / 2 + 1);
        return {rows, columns};
    }
    static bool CanUseSingleRowOutput(size_t length,
                                      size_t last_factor,
                                      size_t threads,
                                      size_t rows_per_block)
    {
        return rows_per_block == 1 && last_factor && threads == length / last_factor;
    }
    // The native first-pass map covers lane+h*threads+w*(length/first_factor).
    // pass_io guards its final partial group; no power-of-two condition is needed.
    static bool CanRegisterInput(size_t threads, size_t workgroup)
    {
        return threads && workgroup && workgroup % threads == 0;
    }
    static bool CanRegisterPre(size_t length, size_t first_factor, size_t threads, size_t wave_size)
    {
        if(!first_factor || !threads)
            return false;
        const auto k = length / first_factor, lanes = std::min(k, threads);
        return first_factor % 2 == 0 && lanes && lanes <= wave_size && (lanes & (lanes - 1)) == 0
               && k % lanes == 0 && threads % lanes == 0;
    }
};

struct RealBufferView
{
    std::vector<size_t> length, stride;
    size_t              dist;
};
