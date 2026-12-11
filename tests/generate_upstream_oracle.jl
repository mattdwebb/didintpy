using DiDInt, DataFrames, CSV
root=joinpath(@__DIR__,"fixtures","upstream_20261211")
published=ARGS[1]=="release"
records=NamedTuple[]
for name in ["common","staggered"], ccc in ["int","region","time","hom"]
 original=CSV.read(joinpath(root,name*".csv"),DataFrame)
 for deletion in 0:8
  d=deletion==0 ? copy(original) : filter(:state => !=(deletion),original)
  d.region="s" .* string.(d.state)
  treated=unique(select(filter(:g => >(0),d),[:region,:g]))
  keyword=published ? (;treated_states=treated.region) : (;treated_regions=treated.region)
  mode=published && ccc=="region" ? "state" : ccc
  f=DataFrame(didint("y","region","time",d; keyword..., treatment_times=Int.(treated.g),
      covariates=["x1","x2"],ccc=mode,agg="sgt",weighting="both",nperm=1,seed=123,truejack=true))
  push!(records,(design=name,ccc=ccc,deletion=deletion,estimate=f.agg_att[1],
      jackknife_se=f.jknifese_agg_att[1],jackknife_p=f.jknifepval_agg_att[1]))
  CSV.write(joinpath(root,"generated_ccc_"*ARGS[1]*".csv"),DataFrame(records))
 end
end
