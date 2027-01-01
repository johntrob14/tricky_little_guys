"""Inkling turn -> '<think>COT</think>RESPONSE'. inkio.to_think, plus turns with several messages (all thinking messages are the CoT, all text messages the response), as vista/from_ids.py."""
import re,inkio
def think(g):
    try: return inkio.to_think(g)
    except AssertionError:
        P=[m for m in re.split(r'<\|end_message\|>',g.replace('<|message_model|>','')) if m]; c=[m[len('<|content_thinking|>'):] for m in P if m.startswith('<|content_thinking|>')]; r=[m[len('<|content_text|>'):] for m in P if m.startswith('<|content_text|>')]
        assert len(c)+len(r)==len(P) and '<|' not in ''.join(c+r),g[:300]; return '<think>'+'\n'.join(c)+'</think>'+'\n'.join(r)
