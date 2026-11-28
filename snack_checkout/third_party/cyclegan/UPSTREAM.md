# CycleGAN upstream source

The Python entry points and modules in this directory are from
[pytorch-CycleGAN-and-pix2pix](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/tree/2a7afba2895d52556dd5dfe07e8555ef657ced6f)
at commit `2a7afba2895d52556dd5dfe07e8555ef657ced6f`. See `LICENSE`.
The local visualizer treats W&B as optional so the training path can run offline.
HTML output on Windows avoids implicitly opening an asyncio loopback socket.
The local inference entry point also supports saving generated images without
duplicating the inputs.
The RPC integration adds a foreground reconstruction loss for A-to-B training
and an optional foreground blend for inference on the default gray Syn backgrounds.
Single-domain inference supports batches of fixed-size images while saving each
image under its own input filename.
