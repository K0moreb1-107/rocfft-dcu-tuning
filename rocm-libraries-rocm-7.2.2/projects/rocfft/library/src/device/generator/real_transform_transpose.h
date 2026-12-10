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
    for(const auto& arg : get_callback_args().arguments)
        f.arguments.append(arg);
    f.body += Declaration{first};
    if(middle)
        f.body += Declaration{second};
    f.body += CallbackLoadDeclaration{"scalar_type", "cbtype"};
    f.body += CallbackStoreDeclaration{"scalar_type", "cbtype"};
    f.body += Declaration{bx, Literal{"blockIdx.x"} % grid_x};
    f.body += Declaration{by, Literal{"blockIdx.x"} / grid_x};
    f.body += Declaration{x, bx * specs.tileX + tx};
    f.body += Declaration{y, by * specs.tileX + ty};

    auto phase = [&](const Variable& value, Expression index) -> StatementList {
        return {Call{inverse ? "TWIDDLE_STEP_MUL_INV" : "TWIDDLE_STEP_MUL_FWD",
                     {Literal{"TWLstep" + std::to_string(specs.largeTwdSteps)}, large, index, value}}};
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
            pair += phase(p, x * y);
            pair += phase(q, x * (r - y));
            pair += Call{"real_pre_pair", {scalar_type}, {p, q, phases[y], own, peer}};
        }
        else
        {
            pair += Assign{q, LoadGlobal{in, (l - x) * is0 + y * is1}};
            pair += Call{"real_post_pair", {scalar_type}, {p, q, phases[x], own, peer}};
            pair += phase(own, x * y);
            pair += phase(peer, (l - x) * y);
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
        read += Assign{first.at(ty, tx), own};
        read += If{pair_owner(x, y), {Assign{second.at(ty, tx), peer}}};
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
        normal += Assign{first.at(ty, tx), p};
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

    if(specs.tileAligned)
        f.body += read;
    else
        f.body += If{And{x < width, y < height}, read};
    f.body += SyncThreads{};
    f.body += Declaration{ox, bx * specs.tileX + ty};
    f.body += Declaration{oy, by * specs.tileX + tx};
    Variable out_own{"tr_out_own", "scalar_type"}, out_peer{"tr_out_peer", "scalar_type"};
    StatementList write{Declaration{out_own, first.at(tx, ty)}};
    if(middle)
    {
        write += StoreGlobal{out, ox * os0 + oy * os1, out_own};
        write += If{pair_owner(ox, oy),
                     {Declaration{out_peer, second.at(tx, ty)},
                      StoreGlobal{out,
                                  inverse ? Expression{ox * os0 + (r - oy) * os1}
                                          : Expression{(l - ox) * os0 + oy * os1},
                                  out_peer}}};
    }
    else if(input)
        write += StoreGlobal{out, ox * os0 + oy * os1, out_own};
    else if(inverse)
    {
        Expression index = 2 * l * ox + oy;
        write += StoreGlobal{real_pointer(out), index, out_own.x()};
        write += StoreGlobal{real_pointer(out), index + l, out_own.y()};
    }
    else
    {
        Variable k{"tr_k", "const size_t"};
        write += Declaration{k, 2 * l * ox + oy};
        write += StoreGlobal{out, Ternary{k <= n / 2, k, n - k},
                             CallExpr{"real_folded_value", {out_own, k, Literal{n}}}};
    }
    const bool has_ordinary = (input && inverse) || (!input && !middle && !inverse);
    if(specs.tileAligned)
    {
        if(has_ordinary)
            f.body += If{ordinary(ox, oy), write};
        else
            f.body += write;
    }
    else
        f.body += If{And{And{ox < width, oy < height}, ordinary(ox, oy)}, write};
    return f;
}

inline Function real_odd_transform_transpose(const std::string& name, const TransposeSpecs& specs)
{
    const auto&        io      = specs.real_io;
    const unsigned int l       = io.columns;
    const unsigned int r       = io.rows;
    const unsigned int n       = io.n;
    const unsigned int hl      = io.OddHalfL();
    const unsigned int p_count = io.OddPairsR();
    const unsigned int hr      = r / 2;
    const bool         inverse = specs.largeTwdDirection == 1;
    const bool         pre     = io.role == RealBlockRole::OddTransposePre;
    const bool         middle  = io.role == RealBlockRole::OddTransposeMiddle;
    const auto         gdims   = io.OddTransposeGridDims(specs.largeTwdDirection);
    const unsigned int grid_x  = static_cast<unsigned int>(gdims.first);

    Variable scalar_type{"scalar_type", "typename"};
    Variable in{"input", "scalar_type", true, true}, out{"output", "scalar_type", true, true};
    Variable large{"twiddles_large", "const scalar_type", true, true};
    Variable phases{"local_twiddles", "const scalar_type", true, true};
    Variable is0{"stride_in0", "const size_t"}, is1{"stride_in1", "const size_t"};
    Variable os0{"stride_out0", "const size_t"}, os1{"stride_out1", "const size_t"};
    Variable tx{"threadIdx.x", "unsigned int"}, ty{"threadIdx.y", "unsigned int"};
    Variable bx{"tr_bx", "const size_t"}, by{"tr_by", "const size_t"};

    const bool         use_16x33 = !pre && !middle && inverse;
    const unsigned int lds_rows  = use_16x33 ? 16 : 32;
    Variable       first{"tr_first", "__shared__ scalar_type", false, false, lds_rows};
    first.size2D = Literal{33};
    Variable       real_tile{"tr_real", "__shared__ real_type_t<scalar_type>", false, false, 32};
    real_tile.size2D = Literal{33};

    Function f(name);
    f.qualifier     = "extern \"C\" __global__";
    f.launch_bounds = specs.tileX * specs.tileY;
    f.arguments     = {in, out, large, phases, is0, is1, os0, os1};
    for(const auto& arg : get_callback_args().arguments)
        f.arguments.append(arg);
    if(pre && !inverse)
        f.body += Declaration{real_tile};
    else
        f.body += Declaration{first};
    f.body += CallbackLoadDeclaration{"scalar_type", "cbtype"};
    f.body += CallbackStoreDeclaration{"scalar_type", "cbtype"};
    f.body += Declaration{bx, Literal{"blockIdx.x"} % grid_x};
    f.body += Declaration{by, Literal{"blockIdx.x"} / grid_x};

    auto phase = [&](const Variable& value, Expression index) -> StatementList {
        return {Call{inverse ? "TWIDDLE_STEP_MUL_INV" : "TWIDDLE_STEP_MUL_FWD",
                     {Literal{"TWLstep" + std::to_string(specs.largeTwdSteps)}, large, index, value}}};
    };

    if(pre && !inverse)
    {
        // D2Z T0: real in[j * R + c] (L x R) -> Z_in[p, j] (P x L)
        Variable c{"tr_c", "const size_t"};
        f.body += Declaration{c, bx * Literal{32} + tx};
        for(unsigned int s = 0; s < 2; ++s)
        {
            Expression ty_in = ty + Literal{16 * s};
            Expression j     = by * Literal{32} + ty_in;
            f.body += If{And{c < Literal{r}, j < Literal{l}},
                         {Assign{real_tile.at(ty_in, tx),
                                 LoadGlobal{real_pointer(in), j * Literal{r} + c}}}};
        }

        f.body += SyncThreads{};

        Variable j_out{"tr_jout", "const size_t"}, p{"tr_p", "const size_t"};
        Variable re{"tr_re", "real_type_t<scalar_type>"}, im{"tr_im", "real_type_t<scalar_type>"};
        f.body += Declaration{j_out, by * Literal{32} + tx};
        f.body += Declaration{p, bx * Literal{16} + ty};
        StatementList wr{
            Declaration{re, real_tile.at(tx, Literal{2} * ty)},
            Declaration{im,
                        Ternary{Literal{2} * p + Literal{1} < Literal{r},
                                real_tile.at(tx, Literal{2} * ty + Literal{1}),
                                Literal{"0.0"}}},
            StoreGlobal{out, p * os1 + j_out * os0, ComplexLiteral{re, im}}};
        f.body += If{And{j_out < Literal{l}, p < Literal{p_count}}, wr};
        return f;
    }

    if(pre && inverse)
    {
        // Z2D T0: Hermitian X[0..N/2] -> H_in[row, j] (H_L x R)
        // Row 0 is self-conjugate; load each unique Hermitian bin 0..hr once and mirror directly.
        Variable row{"tr_row", "const size_t"};
        f.body += Declaration{row, bx * Literal{32} + tx};
        for(unsigned int s = 0; s < 2; ++s)
        {
            Expression ty_in = ty + Literal{16 * s};
            Expression j     = by * Literal{32} + ty_in;
            Variable   k{"tr_k_" + std::to_string(s), "const size_t"};
            Variable   val{"tr_h_" + std::to_string(s), "scalar_type"};
            StatementList row0{
                If{j <= Literal{hr},
                   {Declaration{val, LoadGlobal{in, j * Literal{l}}},
                    StoreGlobal{out, j * os0, val},
                    If{j > Literal{0},
                       {StoreGlobal{out,
                                    (Literal{r} - j) * os0,
                                    ComplexLiteral{val.x(), -val.y()}}}}}}};
            StatementList rd{Declaration{k, j * Literal{l} + row},
                             Declaration{val,
                                         LoadGlobal{in, Ternary{j <= Literal{hr}, k, Literal{n} - k}}},
                             If{j > Literal{hr}, {Assign{val.y(), -val.y()}}},
                             Assign{first.at(ty_in, tx), val}};
            f.body += If{And{row < Literal{hl}, j < Literal{r}},
                         {If{row == Literal{0}, row0}, Else{rd}}};
        }

        f.body += SyncThreads{};

        Variable j_out{"tr_jout", "const size_t"};
        f.body += Declaration{j_out, by * Literal{32} + tx};
        for(unsigned int s = 0; s < 2; ++s)
        {
            Expression ty_out  = ty + Literal{16 * s};
            Expression row_out = bx * Literal{32} + ty_out;
            f.body += If{And{And{j_out < Literal{r}, row_out < Literal{hl}}, row_out > Literal{0}},
                         {StoreGlobal{out, row_out * os1 + j_out * os0, first.at(tx, ty_out)}}};
        }
        return f;
    }

    if(middle && !inverse)
    {
        // D2Z K2: Z[p, k1] (P x L) -> F_tilde[k1, n0] (H_L x R)
        Variable k1{"tr_k1", "const size_t"}, p{"tr_p", "const size_t"};
        Variable k1_conj{"tr_k1c", "const size_t"};
        Variable u{"tr_u", "scalar_type"}, v{"tr_v", "scalar_type"};
        Variable f0{"tr_f0", "scalar_type"}, f1{"tr_f1", "scalar_type"};
        Variable half{"tr_half", "const real_type_t<scalar_type>"};

        f.body += Declaration{k1, bx * Literal{32} + tx};
        f.body += Declaration{p, by * Literal{16} + ty};
        StatementList read;
        read += Declaration{k1_conj, Ternary{k1 == Literal{0}, Literal{0}, Literal{l} - k1}};
        read += Declaration{u, LoadGlobal{in, p * is1 + k1 * is0}};
        read += Declaration{v, LoadGlobal{in, p * is1 + k1_conj * is0}};
        read += Declaration{half, Literal{"0.5"}};
        read += Declaration{f0, ComplexLiteral{(u.x() + v.x()) * half, (u.y() - v.y()) * half}};
        read += Declaration{f1, ComplexLiteral{(u.y() + v.y()) * half, (v.x() - u.x()) * half}};
        read += phase(f0, (Literal{2} * p) * k1);
        read += Assign{first.at(Literal{2} * ty, tx), f0};
        StatementList odd_col;
        odd_col += phase(f1, (Literal{2} * p + Literal{1}) * k1);
        odd_col += Assign{first.at(Literal{2} * ty + Literal{1}, tx), f1};
        read += If{Literal{2} * p + Literal{1} < Literal{r}, odd_col};
        f.body += If{And{k1 < Literal{hl}, p < Literal{p_count}}, read};

        f.body += SyncThreads{};

        Variable ox{"tr_ox", "const size_t"};
        f.body += Declaration{ox, by * Literal{32} + tx};
        for(unsigned int s = 0; s < 2; ++s)
        {
            Expression ty_out = ty + Literal{16 * s};
            Expression oy     = bx * Literal{32} + ty_out;
            f.body += If{And{ox < Literal{r}, oy < Literal{hl}},
                         {StoreGlobal{out, oy * os1 + ox * os0, first.at(tx, ty_out)}}};
        }
        return f;
    }

    if(middle && inverse)
    {
        // Z2D K2: H[k1, n0] (H_L x R) -> Z[p, k1] (P x L)
        Variable n0{"tr_n0", "const size_t"};
        f.body += Declaration{n0, bx * Literal{32} + tx};
        for(unsigned int s = 0; s < 2; ++s)
        {
            Expression ty_in = ty + Literal{16 * s};
            Expression k1    = by * Literal{32} + ty_in;
            Variable   val{"tr_h_" + std::to_string(s), "scalar_type"};
            StatementList rd{Declaration{val, LoadGlobal{in, k1 * is1 + n0 * is0}}};
            rd += phase(val, n0 * k1);
            rd += Assign{first.at(ty_in, tx), val};
            f.body += If{And{n0 < Literal{r}, k1 < Literal{hl}}, rd};
        }

        f.body += SyncThreads{};

        Variable k1{"tr_k1", "const size_t"}, p{"tr_p", "const size_t"};
        Variable a{"tr_a", "scalar_type"}, b{"tr_b", "scalar_type"};
        f.body += Declaration{k1, by * Literal{32} + tx};
        f.body += Declaration{p, bx * Literal{16} + ty};
        StatementList wr;
        wr += Declaration{a, first.at(tx, Literal{2} * ty)};
        wr += Declaration{b, ComplexLiteral{Literal{0}, Literal{0}}};
        wr += If{Literal{2} * p + Literal{1} < Literal{r},
                 {Assign{b, first.at(tx, Literal{2} * ty + Literal{1})}}};
        wr += StoreGlobal{out, p * os1 + k1 * os0, ComplexLiteral{a.x() - b.y(), a.y() + b.x()}};
        wr += If{k1 > Literal{0},
                 {StoreGlobal{out,
                              p * os1 + (Literal{l} - k1) * os0,
                              ComplexLiteral{a.x() + b.y(), b.x() - a.y()}}}};
        f.body += If{And{k1 < Literal{hl}, p < Literal{p_count}}, wr};
        return f;
    }

    if(!middle && !inverse)
    {
        // D2Z K4: Y[k1, k0] (H_L x R) -> X[0..(N-1)/2]
        Variable k0{"tr_k0", "const size_t"};
        f.body += Declaration{k0, bx * Literal{32} + tx};
        for(unsigned int s = 0; s < 2; ++s)
        {
            Expression ty_in = ty + Literal{16 * s};
            Expression k1    = by * Literal{32} + ty_in;
            f.body += If{And{k0 < Literal{r}, k1 < Literal{hl}},
                         {Assign{first.at(ty_in, tx), LoadGlobal{in, k1 * is1 + k0 * is0}}}};
        }

        f.body += SyncThreads{};

        Variable ox{"tr_ox", "const size_t"};
        f.body += Declaration{ox, by * Literal{32} + tx};
        for(unsigned int s = 0; s < 2; ++s)
        {
            Expression ty_out = ty + Literal{16 * s};
            Expression oy     = bx * Literal{32} + ty_out;
            Variable   val{"tr_y_" + std::to_string(s), "scalar_type"};
            Variable   kfull{"tr_kfull_" + std::to_string(s), "const size_t"};
            StatementList wr{Declaration{val, first.at(tx, ty_out)},
                             Declaration{kfull, oy * Literal{l} + ox}};
            wr += If{oy <= Literal{hr}, {StoreGlobal{out, kfull, val}}};
            wr += ElseIf{ox > Literal{0},
                         {StoreGlobal{out, Literal{n} - kfull, CallExpr{"real_conjugate", {val}}}}};
            f.body += If{And{ox < Literal{hl}, oy < Literal{r}}, wr};
        }
        return f;
    }

    // Z2D K4: z[p, n1] (P x L) -> real out[n1 * R + n0]
    Variable n1{"tr_n1", "const size_t"}, p{"tr_p", "const size_t"};
    f.body += Declaration{n1, bx * Literal{32} + tx};
    f.body += Declaration{p, by * Literal{16} + ty};
    f.body += If{And{n1 < Literal{l}, p < Literal{p_count}},
                 {Assign{first.at(ty, tx), LoadGlobal{in, p * is1 + n1 * is0}}}};

    f.body += SyncThreads{};

    Variable n0{"tr_n0", "const size_t"};
    f.body += Declaration{n0, by * Literal{32} + tx};
    for(unsigned int s = 0; s < 2; ++s)
    {
        Expression ty_out = ty + Literal{16 * s};
        Expression oy     = bx * Literal{32} + ty_out;
        Variable   val{"tr_z_" + std::to_string(s), "scalar_type"};
        StatementList wr{Declaration{val, first.at(tx / Literal{2}, ty_out)}};
        wr += StoreGlobal{real_pointer(out),
                          oy * Literal{r} + n0,
                          Ternary{(tx % Literal{2}) != Literal{0}, val.y(), val.x()}};
        f.body += If{And{n0 < Literal{r}, oy < Literal{l}}, wr};
    }
    return f;
}
