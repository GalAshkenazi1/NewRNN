# gpu.jl — GPU transfer utilities (requires CUDA.jl)

"""
    to_gpu(rnn::RNN) -> RNN

Transfer all array fields of an RNN to the GPU (CuArray).
The weight sampler and dynamics bundle closures stay on the CPU.

After this call, all step!, Jacobian, and Lyapunov operations
automatically dispatch to cuBLAS / cuSOLVER via CUDA.jl overloads.

# Example
    rnn = RNN(1000, g, sampler, dynamics)
    rnn_gpu = to_gpu(rnn)
    spectrum = extract_lyapunov_spectrum(rnn_gpu, T, warmup, Quenched())
"""
function to_gpu(rnn::RNN)
    return RNN(
        rnn.N,
        rnn.g,
        CUDA.CuArray(rnn.state),
        CUDA.CuArray(rnn.W),
        CUDA.CuArray(rnn.W_buffer),
        CUDA.CuArray(rnn._mv_buf),
        CUDA.CuArray(rnn._act_buf),
        rnn.weight_sampler!,
        rnn.dynamics!,
    )
end
