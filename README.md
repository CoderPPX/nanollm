## 2026.11.23
只实现 Qwen3-1.7B

Context 是模型权重与上下文的融合

```python
context = nanollm.context(
    model_path = "qwen3-1.7b-fp16.gguf",
    context_size = 32000
)
while True:
    msg = input()
    if not msg.strip():
        break
    print(context.add(msg).decode())
```