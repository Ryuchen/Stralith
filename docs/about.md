# What is Stralith

Stralith is a local inference engine for NVIDIA Blackwell GPUs. It reads existing `.basalt` models and serves them through OpenAI and Anthropic APIs. The Windows build targets an RTX 5070 Ti.

The Windows launcher runs `bin/stralith.exe` with `stralith/qwen4.json`. Check the installation and start the server from the Stralith directory.

```powershell
.\stralith.cmd doctor
.\stralith.cmd serve --combined
```

In another terminal, run `.\stralith.cmd status` to check whether the model is loaded.

## Who founded and builds Stralith

[Ryuchen](https://github.com/Ryuchen) built Stralith from [Basalt](https://github.com/jesdga95/basalt) at [04090743e](https://github.com/jesdga95/basalt/commit/04090743ef1f2478bc07256d438972e8b463f09f). The commit that renamed the engine to Stralith marks the start of the hard fork. Stralith now evolves independently and keeps the `.basalt` model format. Jesús Gulfo created Basalt based on [Strata](https://github.com/Niko1221/Strata).

## Where to find Stralith

- [Stralith source](https://github.com/Ryuchen/Stralith)
- [Building Stralith](../README.md)
- [Configuration](configuration/index.md)
- [Web console](console.md)
- [Contributing to Stralith](../CONTRIBUTING.md)
- [MIT license](../LICENSE) and [third-party notices](../THIRD_PARTY_LICENSES)
