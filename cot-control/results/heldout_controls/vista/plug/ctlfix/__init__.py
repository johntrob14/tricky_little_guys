def register():
    # 1. The DeepSeek-V4.1 classes declare no embedding_modules, so an adapter's lm_head part would be refused. Declare it just before the LoRA manager is built.
    from vllm.v1.worker.lora_model_runner_mixin import LoRAModelRunnerMixin as M
    if not getattr(M, '_ctlfix', False):
        old = M.load_lora_model
        def load(self, model, *a, **k):
            for m in (model, getattr(model, 'language_model', None)):
                if m is not None and type(m).__name__.startswith('DeepseekV41'): type(m).embedding_modules = {'lm_head': 'output_embeddings'}
            return old(self, model, *a, **k)
        M.load_lora_model = load; M._ctlfix = True
    # 2. vllm_xargs={"trace": [token ids]} -> SamplingParams.trace_decode_token_ids (needs --enable-trace-replay)
    try: from vllm.entrypoints.openai.completion.protocol import CompletionRequest as C
    except Exception: return
    if not getattr(C, '_ctlfix', False):
        oldp = C.to_sampling_params
        def tsp(self, *a, **k):
            p = oldp(self, *a, **k); t = (p.extra_args or {}).get('trace')
            if t: p.trace_decode_token_ids = [int(x) for x in t]; p.extra_args = {x: y for x, y in p.extra_args.items() if x != 'trace'} or None
            return p
        C.to_sampling_params = tsp; C._ctlfix = True
