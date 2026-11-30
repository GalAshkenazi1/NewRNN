# verify_s2.jl -- the cheap checks, before the long run.
#
# Written independently of study 1's verifier, for the same reason the runners are independent: a
# shared check would pass or fail for both at once and could not catch a divergence between them.
# Check 6 is the one that matters most -- the exponent far below criticality is known exactly, so
# matching it validates this whole chain against theory rather than against other code.
#
# Run: julia --project=. --threads=4 research-new/studies/s2_start_spread/src/verify_s2.jl

include(joinpath(@__DIR__, "run_s2.jl"))

const OK = Ref(true)
function check(name, ok::Bool, detail = "")
    OK[] &= ok
    println(rpad(ok ? "  PASS" : "  FAIL", 8), rpad(name, 58), detail)
end

println("="^100); println("VERIFY  s2_start_spread"); println("="^100)

units = load_units([1.0, 2.0], 2)

# ---- 1. networks ---------------------------------------------------------------------------
println("\n1. the networks are the Q2 units whose g*_MLE is being judged")
for u in units
    rnn, s, rho = build_network(u.alpha, u.realization)
    check("  a=$(u.alpha) r=$(u.realization): rho vs units.csv", abs(rho - u.rho_q2) < 1e-10,
          "diff = $(abs(rho - u.rho_q2))  (Q2 g*_MLE sits at v=$(round(u.v_mle_q2; digits=3)))")
end

# ---- 2. the start axis ----------------------------------------------------------------------
println("\n2. the starting states")
s = network_seed(1.0, 1)
a1 = start_state(s, 1, 0.1, 500); a2 = start_state(s, 2, 0.1, 500)
check("different directions give different states", a1 != a2)
check("same direction is reproducible", start_state(s, 1, 0.1, 500) == a1)
b1 = start_state(s, 1, 1.0, 500)
check("amplitude scales the SAME direction", isapprox(b1, 10 .* a1; rtol = 1e-12))
for sc in [0.01, 0.1, 1.0]
    v = start_state(s, 1, sc, 4000)
    check("  amplitude $sc gives std ~ $sc", isapprox(std(v), sc; rtol = 0.1),
          "std = $(round(std(v); sigdigits=3))")
end
starts = [(d, sc) for d in 1:3 for sc in [0.01, 0.1, 1.0]]
check("9 distinct starts", length(starts) == 9 &&
      length(unique([start_state(s, d, sc, 200) for (d, sc) in starts])) == 9)

# ---- 3. the gains ---------------------------------------------------------------------------
println("\n3. the gains")
check("5 gains", length(VS) == 5)
check("exactly one is below criticality (the control)", count(<(1.0), VS) == 1, "VS = $VS")
check("the rest bracket where Q2 put g*_MLE",
      minimum(VS[VS .> 1]) <= 1.12 && maximum(VS) >= 1.5,
      "Q2 median v_mle by alpha spans 1.12-1.49")

# ---- 4. block accounting --------------------------------------------------------------------
println("\n4. the from-scratch error bar")
rnn, nseed, _ = build_network(1.0, 1)
rec = max(5 * max(div(div(3000, 40), 5), 1), 5)
r = extract_lyapunov_spectrum(rnn, 500 + 200 + 3000, 500, Quenched();
                              k = 8, align_T = 200, reorth_every = 5,
                              return_diagnostics = true, record_every = rec, n_running = 1)
bl = per_block(r.running.steps, r.running.vals)
check("blocks recovered", length(bl) >= 20, "$(length(bl)) blocks from n_acc=$(r.n_acc)")
check("blocks average back to the reported exponent",
      abs(mean(bl) - r.spectrum[1]) < 1e-6,
      "mean = $(round(mean(bl); digits=9)) vs $(round(r.spectrum[1]; digits=9))")
se = block_bootstrap_se(bl, 500, MersenneTwister(1))
check("bootstrap SE positive and small", isfinite(se) && 0 < se < 0.01, "se = $(round(se; sigdigits=3))")

# ---- 5. the control gain really is a control -------------------------------------------------
println("\n5. at v = 0.90 every starting state must agree (this is the control)")
u = units[1]
vals = Float64[]
for (d, sc) in [(1, 0.01), (2, 0.1), (3, 1.0)]
    rr, ns, _ = build_network(u.alpha, u.realization)
    e = exponent_from(rr, 0.90 * u.g_star_eig, start_state(ns, d, sc, N_NEURONS);
                      acc_T = 2000, n_boot = 200, boot_seed = d)
    push!(vals, e.mle)
end
spread = maximum(vals) - minimum(vals)
check("spread across 3 very different starts ~ 0", spread < 1e-3,
      "spread = $(round(spread; sigdigits=3)), values = $(round.(vals; digits=6))")

# ---- 6. the exact-answer check ----------------------------------------------------------------
println("\n6. deep subcritical: the exponent is known exactly to be log(v)")
for u in units
    rr, ns, _ = build_network(u.alpha, u.realization)
    e = exponent_from(rr, 0.7 * u.g_star_eig, start_state(ns, 1, 0.1, N_NEURONS);
                      acc_T = 3000, n_boot = 200, boot_seed = 1)
    d = abs(e.mle - log(0.7))
    check("  a=$(u.alpha) r=$(u.realization)", d < 1e-3,
          "mle = $(round(e.mle; digits=7)), diff = $(round(d; sigdigits=3))")
end

# ---- 7. autonomous ------------------------------------------------------------------------------
println("\n7. nothing here can drive the network")
code = join([first(split(l, '#')) for l in split(read(joinpath(@__DIR__, "run_s2.jl"), String), '\n')], '\n')
check("no `inputs` keyword is ever passed", !occursin("inputs =", code) && !occursin("inputs=", code))
check("no sigma / white-noise in the code", !occursin("sigma", lowercase(code)) &&
                                             !occursin("white_noise", code))

println("\n" * "="^100)
println(OK[] ? "ALL CHECKS PASSED" : "*** SOMETHING FAILED -- do not launch ***")
println("="^100)
OK[] || exit(1)
