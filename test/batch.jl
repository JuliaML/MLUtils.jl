
@testset "batch and unbatch" begin
    stacked_array=[ 8 9 3 5
                    9 6 6 9
                    9 1 7 2
                    7 4 10 6 ]
    unstacked_array=[[8, 9, 9, 7], [9, 6, 1, 4], [3, 6, 7, 10], [5, 9, 2, 6]]
    
    @test @inferred(unbatch(stacked_array)) == unstacked_array
    @test @inferred(batch(unstacked_array)) == stacked_array

    # no-op for vector of non-arrays
    @test batch([1,2,3]) == [1,2,3]
    @test unbatch([1,2,3]) == [1,2,3]

    # batching multi-dimensional arrays
    x = map(_ -> rand(4), zeros(2, 3))
    @test size(batch(x)) == (4, 2, 3)

    x = map(_ -> rand(4, 5), zeros(2, 3, 6))
    @test size(batch(x)) == (4, 5, 2, 3, 6)

    # generic iterable
    @test batch(ones(2) for i=1:3) == ones(2, 3)
    @test unbatch(ones(2, 3)) == [ones(2) for i=1:3]

    @testset "tuple" begin
        @test batch([(1,2), (3,4)]) == ([1,3], [2,4])
        @test batch([([1,2], [3,4]), ([5,6],[7,8])]) == ([1 5
                                                          2 6], 
                                                         [3 7
                                                          4 8])      
    end

    @testset "named tuple" begin
        @test batch([(a=1,b=2), (a=3,b=4)]) == (a=[1,3], b=[2,4])
        @test batch([(a=1,b=2), (b=4,a=3)]) == (a=[1,3], b=[2,4])
        nt = [(a=[1,2], b=[3,4]), (a=[5,6],b=[7,8])]
        @test batch(nt) == (a = [1 5
                                2 6], 
                            b = [3 7
                                4 8])      
    end

    @testset "dict" begin
        @test batch([Dict(:a=>1,:b=>2), Dict(:a=>3,:b=>4)]) == Dict(:a=>[1,3], :b=>[2,4])
        @test batch([Dict(:a=>1,:b=>2), Dict(:b=>4,:a=>3)]) == Dict(:a=>[1,3], :b=>[2,4])
        d = [Dict(:a=>[1,2], :b=>[3,4]), Dict(:a=>[5,6],:b=>[7,8])]
        @test batch(d) == Dict(:a => [1 5
                                      2 6], 
                                :b => [3 7
                                      4 8])    
    end
end

@testset "batchseq" begin
    bs = batchseq([[1, 2, 3], [4, 5]], 0)
    @test bs[1] == [1, 4]
    @test bs[2] == [2, 5]
    @test bs[3] == [3, 0]

    bs = batchseq([[1, 2, 3], [4, 5]], -1)
    @test bs[1] == [1, 4]
    @test bs[2] == [2, 5]
    @test bs[3] == [3, -1]

    bs = batchseq([[ones(3), ones(3), ones(3)], [zeros(3), zeros(3)]], [-1,-1,-1])
    @test bs isa Vector{Matrix{Float64}}
    @test bs[1] == [1.0 0.0; 1.0 0.0; 1.0 0.0]
    @test bs[2] == [1.0 0.0; 1.0 0.0; 1.0 0.0]
    @test bs[3] ==  [1.0 -1.0; 1.0 -1.0; 1.0 -1.0]

    bs = batchseq([ones(2,4), zeros(2, 3), ones(2,2)])
    @test bs isa Vector{Matrix{Float64}}
    @test bs[1] == [1.0 0.0 1.0; 1.0 0.0 1.0]
    @test bs[2] == [1.0 0.0 1.0; 1.0 0.0 1.0]
    @test bs[3] == [1.0 0.0 0.0; 1.0 0.0 0.0]
    @test bs[4] == [1.0 0.0 0.0; 1.0 0.0 0.0]
end

@testset "batch_sequences" begin
    y = batch_sequence([[1, 2, 3], [10, 20]])
    @test y isa Matrix{Int}
    @test y == [1 10; 2 20; 3 0]

    data = (ones(2, 1), fill(2.0, (2, 3)))
    y = batch_sequence(data, pad=-1)
    @test y[:,:,1] == [1 -1 -1; 1 -1 -1]
    @test y[:,:,2] == [2 2 2; 2 2 2]
end

@testset "batch_packed" begin
    seqs = [[1, 2], Int[], [3, 4, 5]]
    packed = @inferred batch_packed(seqs)
    @test packed == (data = [1, 2, 3, 4, 5], lengths = [2, 0, 3])
    @test segment_positions(packed.lengths) == [1, 2, 1, 2, 3]
    @test isempty(segment_positions(Int[]))
    @test_throws ArgumentError segment_positions([2, -1])

    x = reshape(Float32.(1:12), 2, 2, 3)
    parts = (view(x, :, :, 1:1), view(x, :, :, 2:3))
    @test batch_packed(parts) == (data = x, lengths = [1, 2])

    # Shift each document independently, before concatenating tokens.
    docs = [[1, 2, 3], [4, 5], [6, 7, 8, 9]]
    samples = [(tokens = (d[1:end-1], d[2:end]), mask = isodd.(d[2:end])) for d in docs]
    loader = DataLoader(samples; batchsize = 2, collate = batch_packed)
    a, b = loader
    @test a.lengths == [2, 1]
    @test a.data == (tokens = ([1, 2, 4], [2, 3, 5]), mask = [false, true, true])
    @test b.lengths == [3]
    @test b.data == samples[3]

    reordered = [(x = [1], y = [2]), (y = [4], x = [3])]
    @test batch_packed(reordered).data == (x = [1, 3], y = [2, 4])

    @test_throws ArgumentError batch_packed(Vector{Int}[])
    @test_throws ArgumentError batch_packed([fill(1)])
    @test_throws DimensionMismatch batch_packed(([1], ones(1, 1)))
    @test_throws DimensionMismatch batch_packed([([1],), ([2], [3])])
    @test_throws DimensionMismatch batch_packed([ones(2, 3), ones(3, 2)])
    @test_throws DimensionMismatch batch_packed([(x = [1],), (y = [2],)])
    # Equal total lengths can still hide a boundary mismatch.
    @test_throws DimensionMismatch batch_packed([([1], [2, 3]), ([4, 5], [6])])
end
