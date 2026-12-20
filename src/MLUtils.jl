module MLUtils

using Random
using Statistics
using Distributed: Distributed, addprocs, rmprocs, CachingPool, remotecall_fetch
import Mmap
import CodeTracking
using InteractiveUtils: methodswith
using PrecompileTools: @setup_workload, @compile_workload
import StatsBase: sample
using Tables
using DataAPI
using Base: @propagate_inbounds
using Random: AbstractRNG, shuffle!, rand!, randn!
import ChainRulesCore: rrule
using ChainRulesCore: @non_differentiable, unthunk, AbstractZero,
                      NoTangent, ZeroTangent, ProjectTo

import MLCore: numobs, getobs, getobs!
using SimpleTraits
import NNlib

@traitdef IsTable{X}
@traitimpl IsTable{X} <- Tables.istable(X)

using Compat: stack

# reexport from MLCore
export numobs,
       getobs,
       getobs!

include("datacontainer.jl")
# export AbstractDataContainer # not documented, but could be part of the API in the future

include("obstransform.jl")
export mapobs,
       filterobs,
       groupobs,
       joinobs,
       shuffleobs

include("batchview.jl")
export batchsize, BatchView

include("obsview.jl")
export obsview, ObsView, ObsDim

include("dataloader.jl")
export eachobs, DataLoader

include("parallel.jl")

include("shmem.jl")

include("distributed.jl")
# `close_dataloader_pool` is intentionally not exported: it is a rarely-needed
# cleanup knob, reachable as `MLUtils.close_dataloader_pool()`.

include("folds.jl")
export kfolds,
       leavepout,
       timeseries_kfolds

include("randobs.jl")
export randobs

include("resample.jl")
export oversample,
       undersample

include("slidingwindow.jl")
export slidingwindow

include("splitobs.jl")
export splitobs

include("batch.jl")
export batch,
       batchseq,
       batch_sequence,
       batch_packed,
       segment_positions,
       unbatch

include("utils.jl")
export batched_searchsortedfirst,
       batched_searchsortedlast,
       chunk,
       falses_like,
       fill_like,
       flatten,
       group_counts,
       group_indices,
       normalise,
       ones_like,
       rand_like,
       randn_like,
       rescale,
       rpad_constant,
       sample_categorical,
       sample_logits,
       stack, # in Base since julia v1.9
       topk,
       trues_like,
       unsqueeze,
       unstack,
       zeros_like

include("Datasets/Datasets.jl")
using .Datasets
export Datasets,
       load_iris

include("deprecations.jl")

include("precompile.jl")

end
