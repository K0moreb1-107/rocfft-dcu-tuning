#pragma once
#include "real_transform_common.h"

inline Function real_transform_transpose(const std::string& name, const TransposeSpecs& specs)
{
    const auto& io = specs.real_io;
    const unsigned int l = io.columns, r = io.rows, n = io.n;
    Variable scalar_type{"scalar_type", "typename"};
    const bool inverse = specs.largeTwdDirection == 1;
    const bool middle = io.role == RealBlockRole::TransposeMiddle;
    const bool input = io.role == RealBlockRole::TransposeInput;
    const auto domain = io.TransposeDomain(specs.largeTwdDirection);
    const unsigned int width = domain.first, height = domain.second;
    const unsigned int grid_x = (width + specs.tileX - 1) / specs.tileX;

    Variable in{"input", "scalar_type", true, true}, out{"output", "scalar_type", true, true};
    Variable large{"twiddles_large", "const scalar_type", true, true};
    Variable phases{"local_twiddles", "const scalar_type", true, true};
    Variable pair_phases{"pair_twiddles", "const scalar_type", true, true};
    Variable is0{"stride_in0", "const size_t"}, is1{"stride_in1", "const size_t"};
    Variable os0{"stride_out0", "const size_t"}, os1{"stride_out1", "const size_t"};
    Variable tx{"threadIdx.x", "unsigned int"}, ty{"threadIdx.y", "unsigned int"};
    Variable x{"tr_x", "const size_t"}, y{"tr_y", "const size_t"};
    Variable ox{"tr_ox", "const size_t"}, oy{"tr_oy", "const size_t"};
    Variable bx{"tr_bx", "const size_t"}, by{"tr_by", "const size_t"};
    Variable first{"tr_first", "__shared__ scalar_type", false, false, specs.tileX};
    first.size2D = Literal{specs.tileX + 1};
    Variable second{"tr_second", "__shared__ scalar_type", false, false, specs.tileX};
    second.size2D = Literal{specs.tileX + 1};
    Variable p{"tr_p", "scalar_type"}, q{"tr_q", "scalar_type"};
    Variable own{"tr_own", "scalar_type"}, peer{"tr_peer", "scalar_type"};

    Function f(name);
    f.qualifier = "extern \"C\" __global__";
    f.launch_bounds = specs.tileX * specs.tileY;
    f.arguments = {in, out, large, phases, is0, is1, os0, os1};
    if(middle)
        f.arguments.append(pair_phases);
    for(const auto& arg : get_callback_args().arguments)
        f.arguments.append(arg);
    f.body += Declaration{first};
    if(middle)
        f.body += Declaration{second};
    f.body += CallbackLoadDeclaration{"scalar_type", "cbtype"};
    f.body += CallbackStoreDeclaration{"scalar_type", "cbtype"};
    f.body += Declaration{bx, Literal{"blockIdx.x"} % grid_x};
    f.body += Declaration{by, Literal{"blockIdx.x"} / grid_x};
    Variable i{"tr_i", "unsigned int"};
    Expression tile_row = ty + i * specs.tileY;
    For read_loop{i, 0, i < specs.tileX / specs.tileY, 1};
    read_loop.pragma_unroll = true;
    read_loop.body += Declaration{x, bx * specs.tileX + tx};
    read_loop.body += Declaration{y, by * specs.tileX + tile_row};

    auto phase = [&](const Variable& value, Expression index) -> StatementList {
        return {Call{inverse ? "TWIDDLE_STEP_MUL_INV" : "TWIDDLE_STEP_MUL_FWD",
                     {Literal{"TWLstep" + std::to_string(specs.largeTwdSteps)}, large, index, value}}};
    };
    auto paired_phase = [&](const Variable& a, const Variable& b) -> StatementList {
        Variable w{"tr_w", "const scalar_type"}, s{"tr_s", "const scalar_type"},
            v{"tr_v", "const scalar_type"};
        // N=2*L*R: the reflected phase is W_(2*other)^k * conjugate(W_N^(x*y)).
        StatementList result{
            Declaration{w, CallExpr{"TWLstep" + std::to_string(specs.largeTwdSteps),
                                    {scalar_type}, {large, x * y}}},
            Declaration{s, pair_phases[inverse ? Expression{x} : Expression{y}]},
            Declaration{v, TwiddleMultiplyConjugate{s, w}}};
        if(inverse)
        {
            result += Assign{a, TwiddleMultiplyConjugate{a, w}};
            result += Assign{b, TwiddleMultiplyConjugate{b, v}};
        }
        else
        {
            result += Assign{a, TwiddleMultiply{a, w}};
            result += Assign{b, TwiddleMultiply{b, v}};
        }
        return result;
    };
    auto ordinary = [&](Expression a, Expression b) -> Expression {
        if(input && inverse)
            return a != 0;
        if(!input && !middle && !inverse)
            return b != 0;
        return Literal{"true"};
    };
    auto pair_owner = [&](Expression a, Expression b) -> Expression {
        Expression k = inverse ? b : a;
        const unsigned int d = inverse ? r : l;
        if(d % 2 == 0)
            return And{k != 0, k != d / 2};
        return k != 0;
    };
    auto scalar_component = [&](Expression element, Expression component) -> Expression {
        return LoadGlobal{real_pointer(in), 2 * element + component};
    };

    StatementList read;
    if(middle)
    {
        read += Declaration{p};
        read += Declaration{q};
        read += Declaration{own};
        read += Declaration{peer};
        Expression owner = inverse ? Expression{y} : Expression{x};
        const unsigned int d = inverse ? r : l;
        StatementList zero;
        if(inverse)
        {
            auto g = [&](Expression ell) -> Expression {
                return scalar_component((ell / 2) * is0, ell % 2);
            };
            zero += Assign{own, ComplexLiteral{g(x), g(x + l)}};
        }
        else
        {
            auto endpoint = [&](Expression ell) -> Expression {
                Expression row = Ternary{ell < r, Expression{ell}, ell - r};
                return scalar_component(row * is1, Ternary{ell < r, Literal{0}, Literal{1}});
            };
            zero += Assign{own, ComplexLiteral{endpoint(2 * y), endpoint(2 * y + 1)}};
        }
        read += If{owner == 0, zero};
        StatementList nonzero{Assign{p, LoadGlobal{in, x * is0 + y * is1}}};
        StatementList pair;
        if(inverse)
        {
            pair += Assign{q, LoadGlobal{in, x * is0 + (r - y) * is1}};
            pair += paired_phase(p, q);
            pair += Call{"real_pre_pair", {scalar_type}, {p, q, phases[y], own, peer}};
        }
        else
        {
            pair += Assign{q, LoadGlobal{in, (l - x) * is0 + y * is1}};
            pair += Call{"real_post_pair", {scalar_type}, {p, q, phases[x], own, peer}};
            pair += paired_phase(own, peer);
        }
        if(d % 2 == 0)
        {
            StatementList self;
            if(inverse)
            {
                self += phase(p, x * y);
                self += Assign{own, CallExpr{"real_inverse_middle", {p}}};
            }
            else
            {
                self += Assign{own, CallExpr{"real_conjugate", {p}}};
                self += phase(own, x * y);
            }
            nonzero += If{owner == d / 2, self};
            nonzero += Else{pair};
        }
        else
            nonzero += pair;
        read += Else{nonzero};
        read += Assign{first.at(tile_row, tx), own};
        read += If{pair_owner(x, y), {Assign{second.at(tile_row, tx), peer}}};
    }
    else
    {
        StatementList normal{Declaration{p}};
        if(input)
        {
            if(!inverse)
                normal += Assign{p, ComplexLiteral{LoadGlobal{real_pointer(in), 2 * r * y + x},
                                                   LoadGlobal{real_pointer(in), 2 * r * y + x + r}}};
            else
            {
                Variable k{"tr_k", "const size_t"};
                normal += Declaration{k, 2 * r * y + x};
                normal += Assign{p, LoadGlobal{in, Ternary{k <= n / 2, k, n - k}}};
                normal += Assign{p, CallExpr{"real_folded_value", {p, k, Literal{n}}}};
            }
        }
        else
            normal += Assign{p, LoadGlobal{in, x * is0 + y * is1}};
        normal += Assign{first.at(tile_row, tx), p};
        read += If{ordinary(x, y), normal};

        if(input && inverse)
        {
            StatementList endpoint{Declaration{p, LoadGlobal{in, r * y}},
                                    Declaration{q}, Declaration{own}, Declaration{peer}};
            endpoint += If{y == 0,
                           {Assign{q, LoadGlobal{in, Literal{n / 2}}},
                            Assign{own, ComplexLiteral{p.x() + q.x(), p.x() - q.x()}},
                            StoreGlobal{out, Literal{0}, own}}};
            if(l % 2 == 0)
                endpoint += ElseIf{y == l / 2,
                                    {StoreGlobal{out, y * os1, CallExpr{"real_inverse_middle", {p}}}}};
            endpoint += Else{{Assign{q, LoadGlobal{in, r * (l - y)}},
                               Call{"real_pre_pair", {scalar_type}, {p, q, phases[y], own, peer}},
                               StoreGlobal{out, y * os1, own},
                               StoreGlobal{out, (l - y) * os1, peer}}};
            read += If{And{x == 0, y <= l / 2}, endpoint};
        }
        else if(!input && !inverse)
        {
            StatementList endpoint{Declaration{p, LoadGlobal{in, x * is0}},
                                    Declaration{q}, Declaration{own}, Declaration{peer}};
            endpoint += If{x == 0,
                           {StoreGlobal{out, Literal{0}, ComplexLiteral{p.x() + p.y(), Literal{0}}},
                            StoreGlobal{out, Literal{n / 2}, ComplexLiteral{p.x() - p.y(), Literal{0}}}}};
            if(r % 2 == 0)
                endpoint += ElseIf{x == r / 2,
                                    {StoreGlobal{out, l * x, CallExpr{"real_conjugate", {p}}}}};
            endpoint += Else{{Assign{q, LoadGlobal{in, (r - x) * is0}},
                               Call{"real_post_pair", {scalar_type}, {p, q, phases[x], own, peer}},
                               StoreGlobal{out, l * x, own},
                               StoreGlobal{out, l * (r - x), peer}}};
            read += If{And{y == 0, x <= r / 2}, endpoint};
        }
    }

    read_loop.body += If{And{x < width, y < height}, read};
    f.body += read_loop;
    f.body += SyncThreads{};
    For write_loop{i, 0, i < specs.tileX / specs.tileY, 1};
    write_loop.pragma_unroll = true;
    write_loop.body += Declaration{ox, bx * specs.tileX + tile_row};
    write_loop.body += Declaration{oy, by * specs.tileX + tx};
    StatementList write{Declaration{own, first.at(tx, tile_row)}};
    if(middle)
    {
        write += StoreGlobal{out, ox * os0 + oy * os1, own};
        write += If{pair_owner(ox, oy),
                     {Declaration{peer, second.at(tx, tile_row)},
                      StoreGlobal{out,
                                  inverse ? Expression{ox * os0 + (r - oy) * os1}
                                          : Expression{(l - ox) * os0 + oy * os1},
                                  peer}}};
    }
    else if(input)
        write += StoreGlobal{out, ox * os0 + oy * os1, own};
    else if(inverse)
    {
        Expression index = 2 * l * ox + oy;
        write += StoreGlobal{real_pointer(out), index, own.x()};
        write += StoreGlobal{real_pointer(out), index + l, own.y()};
    }
    else
    {
        Variable k{"tr_k", "const size_t"};
        write += Declaration{k, 2 * l * ox + oy};
        write += StoreGlobal{out, Ternary{k <= n / 2, k, n - k},
                             CallExpr{"real_folded_value", {own, k, Literal{n}}}};
    }
    write_loop.body += If{And{And{ox < width, oy < height}, ordinary(ox, oy)}, write};
    f.body += write_loop;
    return f;
}
