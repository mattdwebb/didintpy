using DiDInt, DataFrames, CSV
root=joinpath(@__DIR__,"fixtures","upstream_20261211")
# Observe the deletion vectors passed to upstream's unmodified SE calculation.
# This changes no estimator, deletion, or filtering logic and edits no source.
source=read(joinpath(dirname(pathof(DiDInt)),"estimate_didint.jl"),String)
definition=match(r"function jackknife_se_pval\(estimates::AbstractVector, full_sample::Real\).*?\nend"s,source).match
Base.include_string(DiDInt,replace(definition,"function jackknife_se_pval("=>"function _audit_original_jackknife_se_pval("))
const audit_vectors=Vector{Vector{Float64}}()
function DiDInt.jackknife_se_pval(estimates::AbstractVector,full_sample::Real)
    push!(Main.audit_vectors,Float64.(estimates))
    return DiDInt._audit_original_jackknife_se_pval(estimates,full_sample)
end
function estimate(d,adjusted,ccc)
    d=copy(d); d.region="s" .* string.(d.state)
    treated=unique(select(filter(:g => >(0),d),[:region,:g]))
    empty!(audit_vectors)
    result=didint("y","region","time",d;treated_regions=treated.region,
        treatment_times=Int.(treated.g),covariates=adjusted ? ["x1","x2"] : nothing,
        ccc=ccc,agg="sgt",weighting="both",nperm=1,seed=123,truejack=true)
    return DataFrame(result)
end
records=NamedTuple[]
cases=[(name,adjusted,"int") for name in ["common","common_sparse","staggered","single_cohorts"] for adjusted in [false,true]]
append!(cases,[("common",true,ccc) for ccc in ["region","time","hom"]])
for (name,adjusted,ccc) in cases
    d=CSV.read(joinpath(root,name*".csv"),DataFrame)
    result=estimate(d,adjusted,ccc)
    deleted=copy(audit_vectors[end])
    @assert length(deleted)==8
    reconstructed=sqrt(7/8*sum((deleted .- sum(deleted)/8).^2))
    @assert abs(reconstructed-result.jknifese_agg_att[1])<2e-12
    for deletion in 0:8
        push!(records,(design=name,adjusted=adjusted,ccc=ccc,deletion=deletion,
            estimate=deletion==0 ? result.agg_att[1] : deleted[deletion],
            jackknife_se=deletion==0 ? result.jknifese_agg_att[1] : NaN,
            jackknife_p=deletion==0 ? result.jknifepval_agg_att[1] : NaN))
    end
    CSV.write(joinpath(root,"generated_internal_jackknife.csv"),DataFrame(records))
    println("validated internal deletions: ",name," ",adjusted," ",ccc)
end
ri=NamedTuple[]
assignments=Matrix(CSV.read(joinpath(root,"common_assignments.csv"),DataFrame;header=false))
for adjusted in [false,true], draw in 0:size(assignments,1)
    d=CSV.read(joinpath(root,"common.csv"),DataFrame)
    if draw>0
        d.g=Int.(assignments[draw,Int.(d.state)])
    end
    result=estimate(d,adjusted,"int")
    push!(ri,(adjusted=adjusted,draw=draw,estimate=result.agg_att[1]))
    CSV.write(joinpath(root,"generated_common_ri.csv"),DataFrame(ri))
end
println("PASS independent common-adoption oracle and shared RI assignments")
