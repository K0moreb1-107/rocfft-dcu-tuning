#pragma once
#include "real_transform_common.h"
#include "stockham_gen_rr.h"

// The ordinary RR core and its first/last pass maps are unchanged.
struct StockhamKernelTRTRTReal : StockhamKernelRR
{
    int direction;
    Variable phases{"trtrt_local_twiddles", "const scalar_type", true, true};

    StockhamKernelTRTRTReal(const StockhamGeneratorSpecs& specs, int direction)
        : StockhamKernelRR(specs)
        , direction(direction)
    {
        // A single radix owns the complete row in one thread and needs no LDS.
        if(factors.size() == 1)
            direct_to_from_reg = true;
    }

    ArgumentList global_arguments() override
    {
        auto args = StockhamKernelRR::global_arguments();
        if(real_io.SmallPhaseLength(direction))
            args.append(phases);
        return args;
    }

    StatementList set_direct_to_from_registers() override
    {
        if(factors.size() == 1)
            return {Declaration{direct_load_to_reg, Literal{"true"}},
                    Declaration{direct_store_from_reg, Literal{"true"}},
                    Declaration{lds_linear, Literal{"true"}}};
        return StockhamKernelRR::set_direct_to_from_registers();
    }

    bool use_static_initial_reg_load() const override
    {
        return interleave_first_pass;
    }

    StatementList calculate_offsets() override
    {
        auto stmts = StockhamKernelRR::calculate_offsets();
        if(interleave_first_pass)
            stmts += Assign{offset_lds, stride_lds * Parens{thread_id % transforms_per_block}};
        return stmts;
    }

    StatementList input_value(Expression      j,
                              Expression      row,
                              const Variable& target,
                              unsigned int    reg) const
    {
        const unsigned int n = real_io.n, r = real_io.rows;
        if(direction == -1)
        {
            Expression index = 2 * r * j + row;
            return {Assign{target,
                           ComplexLiteral{LoadGlobal{real_pointer(buf), index},
                                          LoadGlobal{real_pointer(buf), index + r}}}};
        }
        Variable k{"trtrt_k_" + std::to_string(reg), "const size_t"},
            value{"trtrt_value_" + std::to_string(reg), "scalar_type"};
        return {Declaration{k, 2 * r * j + row},
                Declaration{value, LoadGlobal{buf, Ternary{k <= n / 2, k, n - k}}},
                Assign{target, CallExpr{"real_folded_value", {value, k, Literal{n}}}}};
    }

    template <typename Emit>
    StatementList inverse_pair(Expression j, Emit emit, const std::string& suffix = "") const
    {
        const unsigned int n = real_io.n, r = real_io.rows;
        Variable p{"trtrt_pre_p" + suffix, "scalar_type"},
            q{"trtrt_pre_q" + suffix, "scalar_type"},
            own{"trtrt_pre_own" + suffix, "scalar_type"},
            other{"trtrt_pre_other" + suffix, "scalar_type"};
        StatementList s{Declaration{p, LoadGlobal{buf, r * j}},
                        Declaration{q}, Declaration{own}, Declaration{other}};
        StatementList zero{Assign{q, LoadGlobal{buf, Literal{n / 2}}},
                           Assign{own, ComplexLiteral{p.x() + q.x(), p.x() - q.x()}}};
        zero += emit(Literal{0}, own);
        s += If{j == 0, zero};
        if(length % 2 == 0)
        {
            StatementList self{Assign{own, CallExpr{"real_inverse_middle", {p}}}};
            self += emit(j, own);
            s += ElseIf{j == length / 2, self};
        }
        StatementList pair{Assign{q, LoadGlobal{buf, r * (length - j)}},
                           Call{"real_pre_pair", {scalar_type}, {p, q, phases[j], own, other}}};
        pair += emit(j, own);
        pair += emit(length - j, other);
        s += Else{pair};
        return s;
    }

    StatementList load_odd_trtrt_from_global(bool registers)
    {
        const unsigned int n           = real_io.n;
        const unsigned int l           = real_io.columns;
        const unsigned int r           = real_io.rows;
        const unsigned int active_rows = direction == -1 ? real_io.OddPairsR() : real_io.OddHalfL();
        const unsigned int half_r      = r / 2;
        const bool         interleaved = registers && interleave_first_pass;

        const Variable   input_row{"input_row", "const size_t"};
        const Expression row  = interleaved ? Expression{input_row} : Expression{transform};
        const Expression lane = interleaved ? Expression{thread_id / transforms_per_block}
                                            : Expression{thread_id % threads_per_transform};
        const Expression active
            = interleaved
                  ? Expression{input_row < Literal{active_rows}}
                  : Expression{inbound};

        StatementList s{Assign{thread, thread_id % threads_per_transform}};
        if(interleaved)
        {
            s += Declaration{
                input_row, block_id * transforms_per_block + thread_id % transforms_per_block};
            for(unsigned int i = 0; i < nregisters; ++i)
                s += Assign{R[i], ComplexLiteral{0, 0}};
        }

        auto load = [&](Expression j, unsigned int reg) -> StatementList {
            Variable target = registers ? R[reg] : lds_complex[offset_lds + j];
            if(direction == -1)
            {
                Variable col2{"trtrt_odd_col2_" + std::to_string(reg), "const size_t"};
                Variable re{"trtrt_odd_re_" + std::to_string(reg), "real_type_t<scalar_type>"};
                Variable im{"trtrt_odd_im_" + std::to_string(reg), "real_type_t<scalar_type>"};
                return {Declaration{col2, Literal{2} * row},
                        Declaration{re, LoadGlobal{real_pointer(buf), j * Literal{r} + col2}},
                        Declaration{im, Literal{"0.0"}},
                        If{col2 + Literal{1} < Literal{r},
                           {Assign{im, LoadGlobal{real_pointer(buf), j * Literal{r} + col2 + Literal{1}}}}},
                        Assign{target, ComplexLiteral{re, im}}};
            }
            Variable k{"trtrt_odd_k_" + std::to_string(reg), "const size_t"};
            Variable val{"trtrt_odd_v_" + std::to_string(reg), "scalar_type"};
            return {Declaration{k, j * Literal{l} + row},
                    Declaration{val, LoadGlobal{buf, Ternary{j <= Literal{half_r}, k, Literal{n} - k}}},
                    If{j > Literal{half_r}, {Assign{val.y(), -val.y()}}},
                    Assign{target, val}};
        };

        if(direction == -1)
        {
            s += If{active, pass_io(true, lane, load)};
            return s;
        }

        // Row 0 of odd z2d K1 is self-conjugate; load each unique Hermitian bin once.
        if(registers && factors.size() == 1 && threads_per_transform == 1)
        {
            StatementList row0{Assign{R[0], LoadGlobal{buf, Literal{0}}}};
            for(unsigned int j = 1; j <= half_r; ++j)
            {
                Variable v{"trtrt_odd_r0_v_" + std::to_string(j), "scalar_type"};
                row0 += Declaration{v, LoadGlobal{buf, Literal{j} * Literal{l}}};
                row0 += Assign{R[j], v};
                row0 += Assign{R[r - j], ComplexLiteral{v.x(), -v.y()}};
            }
            s += If{active, {If{row == Literal{0}, row0}, Else{pass_io(true, lane, load)}}};
            return s;
        }

        if(registers)
        {
            Variable idx{"trtrt_odd_r0_idx", "unsigned int"};
            StatementList stage_row0{
                Assign{lds_complex[idx], LoadGlobal{buf, (idx + Literal{1}) * Literal{l}}}};
            s += If{block_id == 0,
                    {For{idx, thread_id, idx < Literal{half_r}, workgroup_size, stage_row0}}};
            s += If{block_id == 0, sync_threads()};

            auto load_row0 = [&](Expression j, unsigned int reg) -> StatementList {
                Variable ridx{"trtrt_odd_j_" + std::to_string(reg), "const unsigned int"};
                Variable val{"trtrt_odd_v0_" + std::to_string(reg), "scalar_type"};
                return {Declaration{ridx, j},
                        Declaration{val},
                        If{ridx == Literal{0}, {Assign{val, LoadGlobal{buf, Literal{0}}}}},
                        ElseIf{ridx <= Literal{half_r}, {Assign{val, lds_complex[ridx - Literal{1}]}}},
                        Else{{Assign{val, lds_complex[Literal{r} - ridx - Literal{1}]},
                              Assign{val.y(), -val.y()}}},
                        Assign{R[reg], val}};
            };
            s += If{active,
                    {If{row == Literal{0}, pass_io(true, lane, load_row0)},
                     Else{pass_io(true, lane, load)}}};
            s += If{block_id == 0, sync_threads()};
            return s;
        }

        Variable j{"trtrt_odd_r0_j", "unsigned int"};
        Variable val{"trtrt_odd_r0_v", "scalar_type"};
        StatementList stage_row0{
            Declaration{val, LoadGlobal{buf, j * Literal{l}}},
            Assign{lds_complex[j], val},
            If{j > Literal{0}, {Assign{lds_complex[Literal{r} - j], ComplexLiteral{val.x(), -val.y()}}}}};
        s += If{block_id == 0, {For{j, thread_id, j <= Literal{half_r}, workgroup_size, stage_row0}}};
        s += If{And{active, row != Literal{0}}, pass_io(true, lane, load)};
        return s;
    }

    StatementList load_from_global(bool registers) override
    {
        if(real_io.role == RealBlockRole::OddTransposeInput)
            return load_odd_trtrt_from_global(registers);
        if(real_io.role != RealBlockRole::TransposeInput)
            return StockhamKernelRR::load_from_global(registers);

        StatementList s{Assign{thread, thread_id % threads_per_transform}};
        if(direction == -1)
        {
            if(registers && interleave_first_pass)
            {
                const Variable input_row{"input_row", "const size_t"};
                s += Declaration{
                    input_row,
                    block_id * transforms_per_block + thread_id % transforms_per_block};
                for(unsigned int i = 0; i < nregisters; ++i)
                    s += Assign{R[i], ComplexLiteral{0, 0}};
                auto load = [&](Expression j, unsigned int reg) {
                    return input_value(j, input_row, R[reg], reg);
                };
                s += If{input_row < Literal{static_cast<unsigned int>(real_io.rows)},
                        pass_io(true, thread_id / transforms_per_block, load)};
                return s;
            }
            auto load = [&](Expression j, unsigned int reg) {
                Variable target = registers ? R[reg] : lds_complex[offset_lds + j];
                return input_value(j, transform, target, reg);
            };
            s += If{inbound, pass_io(true, thread, load)};
            return s;
        }

        auto load = [&](Expression j, unsigned int reg) {
            Variable target = registers ? R[reg] : lds_complex[offset_lds + j];
            return input_value(j, transform, target, reg);
        };

        if(factors.size() == 1)
        {
            StatementList endpoint;
            for(unsigned int j = 0; j <= length / 2; ++j)
                endpoint += inverse_pair(Literal{j}, [&](Expression k, const Variable& v) {
                    return StatementList{Assign{R[k], v}};
                }, "_" + std::to_string(j));
            StatementList active{If{transform == 0, endpoint}, Else{pass_io(true, thread, load)}};
            s += If{inbound, active};
            return s;
        }

        Variable j{"trtrt_pre_j", "unsigned int"};
        auto pair = inverse_pair(j, [&](Expression k, const Variable& v) {
            return StatementList{Assign{lds_complex[k], v}};
        });
        s += If{block_id == 0, {For{j, thread_id, j <= length / 2, workgroup_size, pair}}};
        if(registers)
            s += If{block_id == 0, sync_threads()};

        StatementList rows;
        if(registers)
        {
            auto endpoint = pass_io(true, thread, [&](Expression k, unsigned int reg) {
                return StatementList{Assign{R[reg], lds_complex[k]}};
            });
            rows += If{transform == 0, endpoint};
            rows += Else{pass_io(true, thread, load)};
        }
        else
            rows += If{transform != 0, pass_io(true, thread, load)};
        s += If{inbound, rows};
        if(registers)
            s += If{block_id == 0, sync_threads()};
        return s;
    }

    StatementList output_value(Expression      j,
                               Expression      row,
                               const Variable& value,
                               unsigned int    reg) const
    {
        const unsigned int n = real_io.n, l = real_io.columns;
        if(direction == 1)
        {
            Expression index = 2 * l * j + row;
            return {StoreGlobal{real_pointer(buf), index, value.x()},
                    StoreGlobal{real_pointer(buf), index + l, value.y()}};
        }
        Variable k{"trtrt_k_" + std::to_string(reg), "const size_t"};
        return {Declaration{k, 2 * l * j + row},
                StoreGlobal{buf,
                            Ternary{k <= n / 2, k, n - k},
                            CallExpr{"real_folded_value", {value, k, Literal{n}}}}};
    }

    template <typename Read>
    StatementList forward_pair(Expression j, Read read, const std::string& suffix = "") const
    {
        const unsigned int n = real_io.n, l = real_io.columns;
        Variable p{"trtrt_post_p" + suffix, "scalar_type"},
            q{"trtrt_post_q" + suffix, "scalar_type"},
            own{"trtrt_post_own" + suffix, "scalar_type"},
            other{"trtrt_post_other" + suffix, "scalar_type"};
        StatementList s{Declaration{p, read(j)}, Declaration{q}, Declaration{own}, Declaration{other}};
        s += If{j == 0,
                {StoreGlobal{buf, Literal{0}, ComplexLiteral{p.x() + p.y(), Literal{0}}},
                 StoreGlobal{buf, Literal{n / 2}, ComplexLiteral{p.x() - p.y(), Literal{0}}}}};
        if(length % 2 == 0)
            s += ElseIf{j == length / 2,
                        {StoreGlobal{buf, l * j, CallExpr{"real_conjugate", {p}}}}};
        s += Else{{Assign{q, read(length - j)},
                   Call{"real_post_pair", {scalar_type}, {p, q, phases[j], own, other}},
                   StoreGlobal{buf, l * j, own},
                   StoreGlobal{buf, l * (length - j), other}}};
        return s;
    }

    StatementList store_to_global(bool registers) override
    {
        if(real_io.role != RealBlockRole::TransposeOutput)
            return StockhamKernelRR::store_to_global(registers);

        const bool       interleaved = registers && interleave_last_pass;
        const Variable   output_row{"output_row", "const size_t"};
        const Expression row = interleaved ? output_row : transform;
        const Expression lane = interleaved ? Expression{thread_id / transforms_per_block}
                                            : Expression{thread_id % threads_per_transform};
        auto ordinary = pass_io(false, lane, [&](Expression j, unsigned int reg) {
            return output_value(j, row, registers ? R[reg] : lds_complex[offset_lds + j], reg);
        });
        if(interleaved)
            return {Declaration{output_row,
                                block_id * transforms_per_block + thread_id % transforms_per_block},
                    If{output_row < Literal{static_cast<unsigned int>(real_io.columns)}, ordinary}};
        if(direction == 1)
            return {If{inbound, ordinary}};

        StatementList s;
        if(factors.size() == 1)
        {
            StatementList endpoint;
            for(unsigned int j = 0; j <= length / 2; ++j)
                endpoint += forward_pair(Literal{j}, [&](Expression k) -> Expression { return R[k]; },
                                         "_" + std::to_string(j));
            s += If{And{inbound, transform == 0}, endpoint};
            s += Else{{If{inbound, ordinary}}};
            return s;
        }

        if(registers)
        {
            auto cache = pass_io(false, lane, [&](Expression j, unsigned int reg) {
                return StatementList{Assign{lds_complex[j], R[reg]}};
            });
            StatementList save = sync_threads();
            save += If{And{inbound, transform == 0}, cache};
            save += sync_threads();
            s += If{block_id == 0, save};
        }
        Variable j{"trtrt_post_j", "unsigned int"};
        auto endpoint = forward_pair(j, [&](Expression k) -> Expression { return lds_complex[k]; });
        s += If{block_id == 0,
                {For{j, thread_id, j <= length / 2, workgroup_size, endpoint}}};
        s += If{And{inbound, transform != 0}, ordinary};
        return s;
    }
};
