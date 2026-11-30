# verify_s1.jl -- the cheap checks, before any long run.
#
# This code is new, so nothing about it can be taken on trust from earlier work. The important one
# is check 4: far below criticality the exponent is known exactly to be log(g/g*_eig), so matching
# it validates the whole chain -- network draw, gain scaling, Lyapunov call, block accounting --
# against theory rather than against the old implementation this study is meant to be independent
# of.
#
# Run: julia --project=. --threads=4 research-new/studies/s1_start_rule/src/verify_s1.jl

include(joinpath(@__DIR__, "run_s1.jl"))

const PASS = Ref(true)
function check(name, ok::Bool, detail = "")
    PASS[] &= ok
    println(rpad(ok ? "  PASS" : "  FAIL", 8), rpad(name, 56), detail)
end

println("="^100); println("VERIFY  s1_start_rule"); println("="^100)

units = q2_units([1.0, 2.0], 2)

# ---- 1. the networks are Q2's -------------------------------------------------------------
println("\n1. networks match the Q2 units they claim to be")
for u in units
    rnn, seed, rho = draw_network(u.alpha, u.realization)
    check("  a=$(u.alpha) r=$(u.realization): rho vs units.csv",
          abs(rho - u.rho_q2) < 1e-10, "diff = $(abs(rho - u.rho_q2))")
end

# ---- 2. the start rule actually differs ----------------------------------------------------
println("\n2. the one line the study turns on")
us = unit_seed(1.0, 1)
fixed = [start_seed(us, :fixed, gi) for gi in 1:6]
fresh = [start_seed(us, :fresh, gi) for gi in 1:6]
check("fixed: same seed at every gain", length(unique(fixed)) == 1, "seeds = $(unique(fixed))")
check("fresh: a different seed at every gain", length(unique(fresh)) == 6)
v1 = start_vector(us, :fixed, 1, 50, 0.1); v9 = start_vector(us, :fixed, 9, 50, 0.1)
check("fixed: identical start vectors", v1 == v9)
w1 = start_vector(us, :fresh, 1, 50, 0.1); w9 = start_vector(us, :fresh, 9, 50, 0.1)
check("fresh: different start vectors", w1 != w9)
check("start vectors have the right scale", isapprox(std(start_vector(us, :fixed, 1, 4000, 0.1)),
                                                     0.1; rtol = 0.1))

# ---- 3. the gain grid -----------------------------------------------------------------------
println("\n3. the gain grid")
gs = gain_grid(units[1].g_star_eig; lo = 0.7, hi = 3.0, n = 24)
vs = gs ./ units[1].g_star_eig
check("24 points", length(gs) == 24)
check("spans v = 0.7 .. 3.0", isapprox(vs[1], 0.7; atol = 1e-12) && isapprox(vs[end], 3.0; atol = 1e-12),
      "$(round(vs[1]; digits=4)) .. $(round(vs[end]; digits=4))")
check("log-spaced, ~6.5% steps", isapprox(vs[2]/vs[1], (3.0/0.7)^(1/23); rtol = 1e-12),
      "step = $(round(100*(vs[2]/vs[1]-1); digits=2))%")

# ---- 4. the exact-answer check --------------------------------------------------------------
println("\n4. deep subcritical, autonomous: the exponent must equal log(v) exactly")
println("   (this is what validates the new estimator against theory, not against the old code)")
for u in units
    rnn, useed, _ = draw_network(u.alpha, u.realization)
    x0 = start_vector(useed, :fixed, 1, N_NEURONS, 0.1)
    m = measure(rnn, 0.7 * u.g_star_eig, x0; acc_T = 3000, n_boot = 200, boot_seed = 1)
    d = abs(m.mle - log(0.7))
    check("  a=$(u.alpha) r=$(u.realization)", d < 1e-3,
          "mle = $(round(m.mle; digits=7)), log(0.7) = $(round(log(0.7); digits=7)), diff = $(round(d; sigdigits=3))")
end

# ---- 5. the error bar is sane ----------------------------------------------------------------
println("\n5. the from-scratch error bar")
rnn, useed, _ = draw_network(1.0, 1)
x0 = start_vector(useed, :fixed, 1, N_NEURONS, 0.1)
m = measure(rnn, 1.5 * units[1].g_star_eig, x0; acc_T = 3000, n_boot = 500, boot_seed = 1)
check("blocks recovered", m.n_blocks_used >= 20, "$(m.n_blocks_used) blocks from n_acc=$(m.n_acc)")
check("se_boot finite and positive", isfinite(m.se_boot) && m.se_boot > 0, "se = $(m.se_boot)")
check("se_boot is small vs the dips we hunt (0.05+)", m.se_boot < 0.01, "se = $(round(m.se_boot; sigdigits=3))")
# block means must average back to the reported exponent, or the differencing is wrong
rec = max(5 * max(div(div(3000, 40), 5), 1), 5)
res = extract_lyapunov_spectrum(rnn, 500 + 200 + 3000, 500, Quenched();
                                k = 8, align_T = 200, reorth_every = 5,
                                return_diagnostics = true, record_every = rec, n_running = 1)
bm = block_means(res.running.steps, res.running.vals)
check("block means average back to the exponent",
      abs(mean(bm) - res.spectrum[1]) < 1e-6,
      "mean(blocks) = $(round(mean(bm); digits=8)) vs spectrum = $(round(res.spectrum[1]; digits=8))")

# ---- 6. autonomous ---------------------------------------------------------------------------
println("\n6. nothing here can drive the network")
# Strip comments first -- the header documents that there is no drive here, and a naive text
# search matches its own prose and fails on the documentation rather than on the code.
code = join([first(split(l, '#')) for l in split(read(joinpath(@__DIR__, "run_s1.jl"), String), '\n')], '\n')
check("no `inputs` keyword is ever passed", !occursin("inputs =", code) && !occursin("inputs=", code))
check("no sigma / white-noise in the code", !occursin("sigma", lowercase(code)) &&
                                             !occursin("white_noise", code))
check("no drive reaches the Lyapunov call",
      !occursin("make_white_noise_input", code) && !occursin("make_ou_input", code))

println("\n" * "="^100)
println(PASS[] ? "ALL CHECKS PASSED" : "*** SOMETHING FAILED -- do not launch ***")
println("="^100)
PASS[] || exit(1)
