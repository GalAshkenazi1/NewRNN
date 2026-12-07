using Pkg; Pkg.activate("."; io=devnull)
using HeavyRNN, Random, Statistics, LinearAlgebra, Printf
BLAS.set_num_threads(10)
seeds = [20261102, 20261103, 20261104]

function discstats(fam, N, p, seed)
    r = build_family_rnn(fam, N, p, seed)
    w = vec(r.W); kurt = mean(x->x^4,w)/mean(abs2,w)^2
    ev = eigvals(r.W); a = abs.(ev); rho = maximum(a)
    (rho=rho, f2=count(<(rho/2),a)/N, kurt=kurt)
end

println("A. sigma sweep at N = 3025   (circular law: frac<rho/2 = 0.25)")
@printf("%-10s %10s %12s %12s\n","sigma","kurtosis","rho","frac<rho/2")
for p in (0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5)
    s = [discstats("lognormal", 3025, p, sd) for sd in seeds]
    @printf("%-10.2f %10.1f %6.3f±%-5.3f %6.3f±%-5.3f\n", p,
            mean(x->x.kurt,s), mean(x->x.rho,s), std([x.rho for x in s]),
            mean(x->x.f2,s), std([x.f2 for x in s]))
end
g = [discstats("gauss", 3025, 0.0, sd) for sd in seeds]
@printf("%-10s %10.1f %6.3f±%-5.3f %6.3f±%-5.3f\n","gaussian",
        mean(x->x.kurt,g), mean(x->x.rho,g), std([x.rho for x in g]),
        mean(x->x.f2,g), std([x.f2 for x in g]))

println("\nB. does it CONVERGE with N?  finite-N artefact (log-normal) vs true heavy tail (Levy)")
@printf("%-24s %8s %8s %8s %8s\n","family","N=500","N=1000","N=2000","N=4000")
for (name,fam,p) in [("lognormal sigma=1","lognormal",1.0),
                     ("lognormal sigma=2","lognormal",2.0),
                     ("lognormal sigma=2.5","lognormal",2.5),
                     ("gaussian","gauss",0.0),
                     ("levy alpha=1.5","levy",1.5)]
    vals = Float64[]
    for N in (500,1000,2000,4000)
        push!(vals, mean(sd->discstats(fam,N,p,sd).f2, seeds))
    end
    @printf("%-24s %8.3f %8.3f %8.3f %8.3f\n", name, vals...)
end
println("\nconverging toward 0.25 as N grows = finite-N effect; flat and high = genuinely heavy-tailed")
