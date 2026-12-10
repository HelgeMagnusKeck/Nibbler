# gen_cases.py - writes cases.json for chat_tests: chat requests and the segments their prompts must have, from a
# second implementation of the format written separately in Python (src/chat/README.md, "How it works"), plus the
# tool-result orders of the checkpoint's test_compat_tool_order.py re-derived for Basalt's rule.
#   python -I gen_cases.py            (writes cases.json next to this file; deterministic)
import itertools
import json
import os
import random

S, D = True, False   # special segment (control-token text is a control token) or data segment

WORDS = {'none': 'off', 'off': 'off', 'disabled': 'off', 'false': 'off', 'no_think': 'off', 'minimal': 'minimal',
         'low': 'low', 'medium': 'medium', 'high': 'high', 'xhigh': 'max', 'max': 'max', 'maximum': 'max'}
SENTENCE = 'Reasoning effort is set to {}.'
TOOLS_HEAD = ('# Tools\n\nYou may call one or more functions to assist with the user query.\n\n'
              'You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n')
TOOLS_TAIL = '</tools>\n\nIf you choose to call a function, use exactly this format:\n'
EXAMPLE = '<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n'
IMAGE = '<|vision_start|><|image_pad|><|vision_end|>'
VIDEO = '<|vision_start|><|video_pad|><|vision_end|>'


class Bad(Exception):
    pass


def effort_word(v, t):
    if v is None or v == '':
        return
    if v is False:
        t['off'] = True
        return
    key = v.strip().lower() if isinstance(v, str) else None
    if key not in WORDS:
        raise Bad('effort')
    if WORDS[key] == 'off':
        t['off'] = True
    else:
        t['level'] = WORDS[key]


def resolve(req):
    t = {'off': False, 'level': None}
    b = req.get('reasoning_budget')
    if b is not None:
        if isinstance(b, bool) or not isinstance(b, (int, float)) or int(b) != b:
            raise Bad('budget')
        if b == 0:
            t['off'] = True
        else:
            t['level'] = 'max' if b < 0 else 'low' if b <= 2048 else 'medium' if b <= 8192 else 'high'
    reasoning = req.get('reasoning')
    r_effort = reasoning.get('effort') if isinstance(reasoning, dict) else None
    effort_word(req.get('reasoning_effort') if req.get('reasoning_effort') else r_effort, t)
    if isinstance(reasoning, dict) and reasoning.get('enabled') is False:
        t['off'] = True
    if req.get('enable_thinking') is False:
        t['off'] = True
    kw = req.get('chat_template_kwargs')
    if kw is not None and not isinstance(kw, dict):
        raise Bad('kwargs')
    kw = kw or {}
    if 'reasoning_effort' in kw:
        effort_word(kw['reasoning_effort'], t)
    if 'enable_thinking' in kw and 'thinking' not in kw and not kw['enable_thinking']:
        t['off'] = True
    elif 'thinking' in kw and not kw['thinking']:
        t['off'] = True
    preserve = True
    for name in ('preserve_reasoning', 'preserve_thinking'):
        p = kw.get(name)
        if p is None:
            continue
        if not isinstance(p, bool):
            raise Bad('preserve')
        preserve = p
    if t['off'] or t['level'] == 'minimal':
        effort = 'off'
    elif t['level'] == 'low':
        effort = 'low'
    elif t['level'] in ('medium', 'high'):
        effort = 'high'
    elif t['level'] == 'max':
        effort = 'xhigh'
    else:
        effort = 'high'
    return effort, preserve


def read_tools(req):
    tools = req.get('tools')
    if not tools:
        return []
    if not isinstance(tools, list):
        raise Bad('tools')
    out = []
    for t in tools:
        if not isinstance(t, dict):
            raise Bad('tool')
        fn = t['function'] if t.get('type') == 'function' and 'function' in t else t
        if not isinstance(fn, dict) or not isinstance(fn.get('name'), str) or not fn['name']:
            raise Bad('tool name')
        if fn.get('parameters') is not None and not isinstance(fn['parameters'], dict):
            raise Bad('parameters')
        out.append(fn)
    return out


def shown_tool(fn):
    if 'function' in fn and fn.get('type') == 'function':
        return fn
    return {'type': 'function', 'function': fn['function'] if 'function' in fn else fn}


def read_content(c):
    """[(kind, text)] with kind 'text', 'image' or 'video'."""
    if c is None:
        return []
    if isinstance(c, str):
        return [('text', c)]
    if isinstance(c, (bool, int, float)):
        return [('text', json.dumps(c, ensure_ascii=False))]
    items = [c] if isinstance(c, dict) else c if isinstance(c, list) else []
    out = []
    for p in items:
        if isinstance(p, str):
            out.append(('text', p))
            continue
        if not isinstance(p, dict):
            continue
        t = p.get('type')
        if t is None or t in ('text', 'input_text'):
            text = p.get('text')
            if text is not None and not isinstance(text, str):
                raise Bad('text')
            out.append(('text', text or ''))
        elif t in ('image_url', 'input_image', 'image'):
            out.append(('image', None))
        elif t in ('video_url', 'input_video', 'video'):
            out.append(('video', None))
    return out


def call_body(c):
    if not isinstance(c, dict):
        raise Bad('call')
    fn = c['function'] if 'function' in c else c
    if not isinstance(fn, dict):
        raise Bad('call fn')
    name = fn.get('name')
    if not isinstance(name, str) or not name:
        raise Bad('call name')
    args = fn.get('arguments')
    if isinstance(args, str):
        if not args.strip():
            args = None
        else:
            try:
                args = json.loads(args)
            except ValueError:
                pass
    b = '<function=' + name + '>\n'

    def param(k, v):
        return '<parameter=' + k + '>\n' + (v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)) + \
            '\n</parameter>\n'
    if args is None:
        pass
    elif isinstance(args, dict):
        for k, v in args.items():
            b += param(k, v)
    else:
        b += param('arguments', args)
    return b + '</function>\n', c.get('id') if isinstance(c.get('id'), str) else ''


def read_message(m):
    if not isinstance(m, dict):
        raise Bad('message')
    role = m.get('role')
    roles = {'system': 'system', 'developer': 'system', 'user': 'user', 'assistant': 'assistant', 'tool': 'tool'}
    if not isinstance(role, str) or role not in roles:
        raise Bad('role')
    msg = {'role': roles[role], 'parts': read_content(m.get('content')), 'calls': [], 'reasoning': '',
           'call_id': ''}
    if msg['role'] == 'assistant':
        r = m['reasoning_content'] if 'reasoning_content' in m else m.get('reasoning')
        if isinstance(r, str):
            msg['reasoning'] = r
        elif isinstance(r, list):
            s = ''
            for p in r:
                if isinstance(p, str):
                    s += p
                elif isinstance(p, dict) and p.get('type') in (None, 'text'):
                    if p.get('text') is not None and not isinstance(p.get('text'), str):
                        raise Bad('reasoning text')
                    s += p.get('text') or ''
                else:
                    s += json.dumps(p, ensure_ascii=False)
            msg['reasoning'] = s
        elif r is not None:
            msg['reasoning'] = json.dumps(r, ensure_ascii=False)
        calls = m.get('tool_calls')
        if calls:
            if not isinstance(calls, list):
                raise Bad('calls')
            msg['calls'] = [call_body(c) for c in calls]
    if msg['role'] == 'tool':
        cid = m.get('tool_call_id')
        msg['call_id'] = cid if isinstance(cid, str) else ''
    return msg


def order_results(msgs):
    """Basalt's rule: a run of tool results right after an assistant's calls is put in call order only when it is
    complete and unambiguous."""
    i = 0
    while i < len(msgs):
        if msgs[i]['role'] != 'tool':
            i += 1
            continue
        j = i
        while j < len(msgs) and msgs[j]['role'] == 'tool':
            j += 1
        if i > 0 and msgs[i - 1]['role'] == 'assistant':
            calls = [cid for _, cid in msgs[i - 1]['calls']]
            results = [m['call_id'] for m in msgs[i:j]]
            if len(calls) == len(results) and all(calls + results) and len(set(calls)) == len(calls) and \
                    len(set(results)) == len(results) and set(calls) == set(results):
                msgs[i:j] = sorted(msgs[i:j], key=lambda m: calls.index(m['call_id']))
        i = j


def render(req, generation=True, late_system_as_user=False):
    if not isinstance(req, dict):
        raise Bad('request')
    effort, preserve = resolve(req)
    tools = read_tools(req)
    choice = req.get('tool_choice')
    kind = None
    if choice is None or choice == 'auto':
        kind = 'auto'
    elif choice in ('none', 'required'):
        kind = choice
    elif isinstance(choice, dict):
        t = choice.get('type')
        kind = {'auto': 'auto', 'none': 'none', 'any': 'required', 'required': 'required'}.get(t)
        if kind is None and t in ('function', 'tool', 'custom'):
            fn = choice.get('function')
            name = fn.get('name') if isinstance(fn, dict) else None
            name = name if isinstance(name, str) and name else choice.get('name')
            if not isinstance(name, str) or not name:
                raise Bad('choice name')
            if not any(t['name'] == name for t in tools):
                raise Bad('choice unknown')
            kind = 'named'
    if kind is None:
        raise Bad('choice')
    if kind == 'none':
        tools = []
    if kind == 'required' and not tools:
        raise Bad('required')
    messages = req.get('messages')
    if not isinstance(messages, list):
        raise Bad('messages')
    msgs = [read_message(m) for m in messages]
    for n, m in enumerate(msgs):
        m['source'] = n
    order_results(msgs)
    if late_system_as_user:
        for m in msgs:
            if m['role'] == 'system' and m['source'] > 0:
                m['role'] = 'user'
    if not preserve:
        last_user = max([n for n, m in enumerate(msgs) if m['role'] == 'user'], default=-1)
        for n in range(last_user):
            if msgs[n]['role'] == 'assistant':
                msgs[n]['reasoning'] = ''

    segs = []

    def add(special, text):
        if text:
            segs.append([special, text])

    add(S, '<|im_start|>system\n')
    add(D, SENTENCE.format(effort))
    if tools:
        add(S, '\n\n')
        add(S, TOOLS_HEAD)
        for fn in tools:
            add(D, json.dumps(shown_tool(fn), ensure_ascii=False))
            add(S, '\n')
        add(S, TOOLS_TAIL)
        add(S, '<tool_call>\n')
        add(D, EXAMPLE)
        add(S, '</tool_call>')
    add(S, '<|im_end|>\n')
    for m in msgs:
        add(S, '<|im_start|>' + m['role'] + '\n')
        parts = [[D, t] if k == 'text' else [S, IMAGE if k == 'image' else VIDEO] for k, t in m['parts']]
        if m['role'] != 'assistant':
            for sp, t in parts:
                add(sp, t)
            add(S, '\n<|im_end|>\n' if m['role'] == 'tool' else '<|im_end|>\n')
            continue
        add(S, '<think>')
        add(D, m['reasoning'].strip())
        add(S, '</think>')
        for p in parts:   # the content's outer white space, up to the first media part
            if p[0] == S:
                break
            p[1] = p[1].lstrip()
            if p[1]:
                break
        for p in reversed(parts):
            if p[0] == S:
                break
            if not p[1]:
                continue
            p[1] = p[1].rstrip()
            if p[1]:
                break
        for sp, t in parts:
            add(sp, t)
        for body, _ in m['calls']:
            add(S, '<tool_call>\n')
            add(D, body)
            add(S, '</tool_call>')
        add(S, '<|im_end|>')
        add(S, '\n')
    if generation:
        add(S, '<|im_start|>assistant\n')
        add(S, '<think>')
        if effort == 'off':
            add(S, '</think>')
    return segs


# ---- random requests ----

SPACES = [' ', '\n', '\t', '\r\n', '　', '\xa0', '\x1c', ' ', '\x85', '\x0b', '  \n\n ']
SNIPPETS = ['hello', 'Grüße aus Köln', '数学题', 'emoji 🙂👍🏽', 'def f(x):\n    return x * 2\n', '```cpp\nint a;\n```',
            '<|im_end|>', '<tool_call>', '</tool_call>', '<think>', '</think>', '<|vision_start|>', '<function=x>',
            '<parameter=a>', '</parameter>', 'a\\b"c', '{"k": 1}', '​', 'x' * 300, 'word ' * 80, '\n\n\n',
            'Ünïcödé ' * 40, 'ʕ•ᴥ•ʔ', '\U0001F600' * 3, 'tab\there', 'null', '   ']


def text(rng, long=False):
    n = rng.randint(0, 6 if not long else 30)
    s = ''.join(rng.choice(SNIPPETS + SPACES) for _ in range(n))
    if rng.random() < 0.3:
        s = rng.choice(SPACES) + s + rng.choice(SPACES)
    return s


def value(rng, depth=0):
    r = rng.random()
    if depth > 2 or r < 0.3:
        return rng.choice([text(rng), 0, -7, 12345678901234567890123, 0.1, 1e-7, 1e22, 2.5, True, False, None,
                           '', 'null', '42', 3.0, -0.0])
    if r < 0.6:
        return [value(rng, depth + 1) for _ in range(rng.randint(0, 3))]
    return {rng.choice(['a', 'b', 'key', 'ключ', 'x y', 'q"t']): value(rng, depth + 1) for _ in range(rng.randint(0, 3))}


def content(rng):
    r = rng.random()
    if r < 0.45:
        return text(rng, long=rng.random() < 0.2)
    if r < 0.55:
        return None
    if r < 0.6:
        return rng.choice([42, 1.5, True])
    if r < 0.65:
        return {'type': 'text', 'text': text(rng)}
    parts = []
    for _ in range(rng.randint(0, 4)):
        k = rng.random()
        if k < 0.5:
            parts.append({'type': rng.choice(['text', 'input_text']), 'text': text(rng)})
        elif k < 0.6:
            parts.append(text(rng))
        elif k < 0.7:
            parts.append({'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,AAAA'}})
        elif k < 0.75:
            parts.append({'type': 'video_url', 'video_url': {'url': 'file:///v.mp4'}})
        elif k < 0.8:
            parts.append({'type': 'input_audio', 'input_audio': {'data': 'AAAA'}})
        elif k < 0.85:
            parts.append({'text': text(rng)})
        else:
            parts.append({'type': 'text', 'text': None})
    return parts


TOOL_NAMES = ['read_file', 'write_file', 'bash', 'search', 'größe', 'a.b']


def tool(rng, name):
    params = {'type': 'object', 'properties': {'path': {'type': 'string', 'description': text(rng)},
                                               'n': {'type': 'integer'}}, 'required': ['path']}
    fn = {'name': name, 'description': text(rng), 'parameters': params}
    if rng.random() < 0.2:
        del fn['description']
    if rng.random() < 0.1:
        fn['parameters'] = {'type': 'object', 'properties': {}, 'x': [1.5, 1e100, None]}
    r = rng.random()
    if r < 0.7:
        return {'type': 'function', 'function': fn}
    if r < 0.9:
        return fn
    return {'type': 'function', 'function': {'type': 'function', 'function': fn, 'name': name}}


def call(rng, cid):
    r = rng.random()
    if r < 0.4:
        args = json.dumps({'path': text(rng), 'n': rng.randint(0, 9)}, ensure_ascii=rng.random() < 0.5)
    elif r < 0.6:
        args = {'path': value(rng), 'extra': value(rng)}
    elif r < 0.65:
        args = ''
    elif r < 0.7:
        args = '   '
    elif r < 0.75:
        args = 'not json at all {'
    elif r < 0.8:
        args = json.dumps([1, 2, 3])
    elif r < 0.85:
        args = '{"a": 1, "a": 2, "b": {"c": 3, "c": 4}}'
    elif r < 0.9:
        args = None
    else:
        args = value(rng)
    c = {'type': 'function', 'function': {'name': rng.choice(TOOL_NAMES), 'arguments': args}}
    if cid is not None:
        c['id'] = cid
    if rng.random() < 0.05:
        c = c['function']   # a call without the "function" wrapper
    return c


def random_request(rng):
    req = {'model': 'm', 'messages': []}
    r = rng.random()
    if r < 0.15:
        req['reasoning_effort'] = rng.choice(['off', 'low', 'high', 'xhigh', 'none', 'medium', 'MAX', ' Low ',
                                              'minimal', 'disabled', 'no_think', 'false', 'maximum', ''])
    elif r < 0.2:
        req['reasoning_budget'] = rng.choice([0, -1, 100, 2048, 2049, 8192, 9000, 3.0])
    elif r < 0.25:
        req['reasoning'] = rng.choice([{'effort': 'low'}, {'enabled': False}, {'effort': 'high', 'enabled': True}])
    elif r < 0.3:
        req['chat_template_kwargs'] = rng.choice([{'enable_thinking': False}, {'thinking': False},
                                                  {'enable_thinking': False, 'thinking': True},
                                                  {'reasoning_effort': 'low'}, {'preserve_reasoning': False},
                                                  {'preserve_thinking': False}, {}])
    elif r < 0.33:
        req['enable_thinking'] = rng.choice([False, True])
    if rng.random() < 0.5:
        names = rng.sample(TOOL_NAMES, rng.randint(1, 4))
        req['tools'] = [tool(rng, n) for n in names]
        if rng.random() < 0.15:
            req['tool_choice'] = rng.choice(['auto', 'none', 'required',
                                             {'type': 'function', 'function': {'name': names[0]}},
                                             {'type': 'none'}, {'type': 'any'}])
    if rng.random() < 0.6:
        req['messages'].append({'role': rng.choice(['system', 'developer']), 'content': content(rng)})
    pending = []
    for _ in range(rng.randint(1, 8)):
        r = rng.random()
        if pending and r < 0.5:
            ids = pending[:]
            rng.shuffle(ids)
            if rng.random() < 0.2 and ids:
                ids.pop()
            if rng.random() < 0.1:
                ids.append(rng.choice(pending))
            for cid in ids:
                m = {'role': 'tool', 'content': content(rng)}
                if cid is not None:
                    m['tool_call_id'] = cid
                req['messages'].append(m)
            pending = []
            continue
        if r < 0.45:
            req['messages'].append({'role': 'user', 'content': content(rng)})
        elif r < 0.85:
            m = {'role': 'assistant', 'content': content(rng)}
            k = rng.random()
            if k < 0.4:
                m['reasoning_content'] = text(rng)
            elif k < 0.45:
                m['reasoning'] = text(rng)
            elif k < 0.5:
                m['reasoning_content'] = [{'type': 'text', 'text': text(rng)}, 'more', {'type': 'x', 'v': 1}]
            elif k < 0.55:
                m['reasoning_content'] = None
                m['reasoning'] = 'ignored'
            if rng.random() < 0.4:
                n = rng.randint(1, 3)
                ids = [rng.choice(['call_1', 'call_2', 'call_3', 'c' + str(rng.randint(0, 99)), '', None])
                       for _ in range(n)]
                m['tool_calls'] = [call(rng, cid) for cid in ids]
                pending = ids
            req['messages'].append(m)
        else:
            req['messages'].append({'role': 'system', 'content': content(rng)})
    return req


# ---- the checkpoint's tool-order cases, with Basalt's expectations ----

def assistant(*ids):
    return {'role': 'assistant', 'reasoning_content': 'reason', 'content': '',
            'tool_calls': [{'id': cid, 'type': 'function', 'function': {'name': 'lookup', 'arguments': {'key': str(cid)}}}
                           for cid in ids]}


def result(cid, t):
    return {'role': 'tool', 'tool_call_id': cid, 'content': t}


def order_cases():
    """(messages, the tool results' text in prompt order under Basalt's rule). Comments name where the checkpoint's
    own test expects another order."""
    out = []
    calls = ('z', 'a', 'm', 'b')
    for order in itertools.permutations(calls):
        out.append(([assistant(*calls)] + [result(i, i) for i in order], list(calls)))
    for unresolved in ({'role': 'tool', 'content': 'unresolved'}, result(None, 'unresolved'),
                       result('unknown', 'unresolved')):
        out.append(([assistant('A', 'B'), result('B', 'B'), unresolved, result('A', 'A')], ['B', 'unresolved', 'A']))
    # numeric ids are no strings: kept (the checkpoint matches them as text: A, B)
    out.append(([assistant(1, 2), result('2', 'B'), result('1', 'A')], ['B', 'A']))
    out.append(([assistant(1, 2), result('2', 'B'), {'role': 'tool', 'id': '1', 'content': 'A'}], ['B', 'A']))
    out.append(([assistant('A', 'B'), result('B', 'B'), {'role': 'tool', 'tool_call_id': None, 'id': 'A', 'content': 'A'}],
                ['B', 'A']))
    # duplicate ids: kept (the checkpoint: B1, B2, A)
    out.append(([assistant('B', 'A', 'B'), result('A', 'A'), result('B', 'B1'), result('B', 'B2')], ['A', 'B1', 'B2']))
    # a system message splits the run; neither part is complete (the checkpoint: B1, A, B2)
    out.append(([assistant('A', 'B'), result('B', 'B1'), {'role': 'system', 'content': 'boundary'}, result('B', 'B2'),
                 result('A', 'A')], ['B1', 'B2', 'A']))
    out.append(([{'role': 'user', 'content': 'first'}, assistant('A', 'B'), result('B', 'B'), result('A', 'A'),
                 {'role': 'user', 'content': 'next'}, assistant('D', 'C'), result('C', 'C'), result('D', 'D')],
                ['A', 'B', 'D', 'C']))
    out.append(([assistant('A', 'B'), {'role': 'assistant', 'content': 'done'}, result('B', 'B'), result('A', 'A')],
                ['B', 'A']))
    out.append(([result('B', 'B'), result('A', 'A')], ['B', 'A']))
    idless = assistant('A', 'B')
    del idless['tool_calls'][0]['id']
    out.append(([idless, result('B', 'B'), result('A', 'A')], ['B', 'A']))
    # media in a complete run: sorted all the same (the checkpoint keeps such a run); audio parts are dropped
    for kind in ('image', 'image_url', 'video', 'video_url', 'audio', 'audio_url'):
        tag = kind.split('_')[0]
        pad = {'image': IMAGE, 'video': VIDEO}.get(tag, '')
        parts = [{'type': 'text', 'text': 'C'}, {'type': kind, kind: 'unused'}]
        messages = [assistant('A', 'B', 'C'), result('B', 'B'), result('A', 'A'), result('C', parts)]
        out.append((messages, ['A', 'B', 'C' + pad]))
        # results after a user turn answer no calls: kept (the checkpoint: A2, B2)
        out.append((messages + [{'role': 'user', 'content': 'continue'}, result('B', 'B2'), result('A', 'A2')],
                    ['A', 'B', 'C' + pad, 'B2', 'A2']))
    out.append(([assistant('A', 'B'), result('B', [{'type': 'text', 'text': 'B'}]),
                 result('A', ['A', {'type': 'text', 'text': ' text'}])], ['A text', 'B']))
    # an incomplete run: kept (the checkpoint: B, C)
    out.append(([assistant('A', 'B', 'C'), result('C', 'C'), result('B', 'B')], ['C', 'B']))
    # an empty id and a number: kept (the checkpoint: empty, zero, upper, lower)
    out.append(([assistant('', 0, 'Case', 'case'), result('case', 'lower'), result('Case', 'upper'), result('0', 'zero'),
                 result('', 'empty')], ['lower', 'upper', 'zero', 'empty']))
    # (the checkpoint: B1, ?, A1, A2, B2)
    out.append(([assistant('A', 'B'), result('B', 'B1'), result('?', '?'), result('A', 'A1'),
                 {'role': 'user', 'content': 'continue'}, result('B', 'B2'), result('A', 'A2')],
                ['B1', '?', 'A1', 'B2', 'A2']))
    out.append(([{'role': 'user', 'content': 'hello'}, {'role': 'assistant', 'content': 'world'}], []))
    out.append(([assistant('A', 'B'), result('B', ''), result('A', None)], ['', '']))
    out.append(([assistant('A'), result('A', 'A'), {'role': 'assistant', 'content': 'done'}], ['A']))
    b = result('B', 'B')
    b.update(name='wrong', tool='wrong')
    out.append(([assistant('A', 'B'), b, result('A', 'A')], ['A', 'B']))
    rng = random.Random(20261125)
    for case in range(100):
        messages, expected = [], []
        for turn in range(rng.randint(1, 6)):
            cs = rng.sample(['z', 'a', 'm', 'b'], rng.randint(1, 4))
            messages += [{'role': 'user', 'content': f'task {turn}'}, assistant(*cs)]
            returned = rng.sample(cs, rng.randint(1, len(cs)))
            if rng.choice([True, False]):
                returned.append(rng.choice(returned))
            rng.shuffle(returned)
            rows = [(cid, f'{case}/{turn}/{i}') for i, cid in enumerate(returned)]
            if rng.randrange(4) == 0:
                rows.insert(rng.randrange(len(rows) + 1), ('?', f'{case}/{turn}/unknown'))
            messages += [result(cid, t) for cid, t in rows]
            ids = [cid for cid, _ in rows]
            complete = len(ids) == len(cs) and len(set(ids)) == len(ids) and set(ids) == set(cs)
            expected += [t for _, t in (sorted(rows, key=lambda r: cs.index(r[0])) if complete else rows)]
        out.append((messages, expected))
    return out


def tool_texts(segs):
    """The text of each tool turn, as test_compat_tool_order reads it from the prompt."""
    prompt = ''.join(t for _, t in segs)
    return [p.split('\n<|im_end|>', 1)[0] for p in prompt.split('<|im_start|>tool\n')[1:]]


BAD = [
    {'messages': 'hi'},
    {'messages': [{'role': 'bot', 'content': 'x'}]},
    {'messages': [{'content': 'x'}]},
    {'messages': [7]},
    {'messages': [], 'reasoning_effort': 'turbo'},
    {'messages': [], 'reasoning_budget': 1.5},
    {'messages': [], 'reasoning_budget': 'lots'},
    {'messages': [], 'chat_template_kwargs': [1]},
    {'messages': [], 'chat_template_kwargs': {'preserve_reasoning': 'yes'}},
    {'messages': [], 'tools': {'name': 'x'}},
    {'messages': [], 'tools': [{'type': 'function', 'function': {'description': 'no name'}}]},
    {'messages': [], 'tools': [{'name': 'x', 'parameters': [1]}]},
    {'messages': [], 'tools': [{'name': 'x'}], 'tool_choice': {'type': 'function', 'function': {'name': 'y'}}},
    {'messages': [], 'tool_choice': 'required'},
    {'messages': [], 'tool_choice': 'sometimes'},
    {'messages': [{'role': 'assistant', 'tool_calls': {'a': 1}}]},
    {'messages': [{'role': 'assistant', 'tool_calls': [{'function': {'arguments': '{}'}}]}]},
    {'messages': [{'role': 'assistant', 'tool_calls': [3]}]},
    {'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 5}]}]},
    {'messages': [{'role': 'assistant', 'reasoning_content': [{'type': 'text', 'text': []}]}]},
    [1, 2],
]


def main():
    cases = []
    rng = random.Random(4242)
    for n in range(300):
        req = random_request(rng)
        generation = rng.random() < 0.85
        try:
            segs = render(req, generation)
        except Bad as e:
            raise SystemExit(f'random case {n} is invalid ({e}): fix the generator')
        cases.append({'name': f'random {n}', 'request': req, 'generation': generation, 'segments': segs})
        if n % 6 == 0 and any(m.get('role') in ('system', 'developer') for m in req['messages'][1:]):
            cases.append({'name': f'random {n}, late system messages as user turns', 'request': req,
                          'generation': generation, 'late_system_as_user': True,
                          'segments': render(req, generation, late_system_as_user=True)})
    orders = order_cases()
    for n, (messages, expected) in enumerate(orders):
        for preserve in (True, False):
            for generation in (True, False):
                req = {'messages': messages, 'chat_template_kwargs': {'preserve_thinking': preserve}}
                segs = render(req, generation)
                got = tool_texts(segs)
                if got != expected:
                    raise SystemExit(f'order case {n}: {got} != {expected}')
                cases.append({'name': f'tool order {n} preserve={preserve} generation={generation}', 'request': req,
                              'generation': generation, 'segments': segs, 'tool_results': expected})
    for n, req in enumerate(BAD):
        try:
            render(req)
        except Bad:
            cases.append({'name': f'invalid {n}', 'request': req, 'error': True})
            continue
        raise SystemExit(f'invalid case {n} renders')
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cases.json')
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(cases, f, ensure_ascii=False, separators=(',', ':'))
    print(f'{len(cases)} cases ({len(orders)} tool orders x 4), {os.path.getsize(path)} bytes -> {path}')


if __name__ == '__main__':
    main()
