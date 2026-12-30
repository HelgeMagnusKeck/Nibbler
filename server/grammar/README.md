# server/grammar - structured output

A request can demand that its reply is JSON of a given schema, or that the tool calls in it follow the tools' schemas.
The server writes a grammar for what such a reply may be, compiles it once into a `nibbler::Grammar`, and the engine
asks it before every token which ones may come next. Nothing here knows a model: the vocabulary, the way it writes a
tool call and the token that ends a reply come from its `nibbler::Front`.

| File | What |
|---|---|
| `structured.h` | what the routes use: the answer format, the plan for a request, its grammar text, and the cache of texts, grammars and refusals |
| `language.h` | what is read from a front: `Language`, with the vocabulary and the call format taken apart (`CallSyntax`) |
| `vocabulary.h` | the tokens' bytes, which are control tokens, and the text tokens as a trie |
| `json_schema.h` | JSON schema -> grammar rules; any JSON; whole answers. With `schema_regex` (patterns, formats), `schema_numbers` (digit grammars), `schema_guard` (constrained strings inside a tool call), `schema_compiler.h` (the forms the tool calls need beyond it), `gbnf_writer` (grammar text and its final check) |
| `tool_calls.h`, `text_kinds.h` | tools -> grammar rules in the model's call format |
| `gbnf.h` | grammar text -> `nibbler::Grammar`: `gbnf_parse`, `gbnf_fsm` (automaton), `gbnf_mask` (token masks), `gbnf_state` (a request's state) |

## A request

1. `read_answer_format` reads `response_format`; the route calls the field what the client called it.
2. `make_plan` decides from the format, the tools, `tool_choice` and whether calls may be parallel what the reply is held to
   (`Shape`) and when the grammar begins: with the reply, after the thinking, or after each token that opens a call.

   | Request | Shape |
   |---|---|
   | a format, no tools it may call | `answer`: one JSON value |
   | a format and tools | `answer_or_calls`: one JSON value or calls, never both |
   | `tool_choice` required or named, a strict tool among those it allows | `calls`: calls only |
   | a strict tool, no format | `one_call`: free text; each call the model opens is held from its opening token on |
   | anything else | `none` |

3. `Cache::get` gives the grammar. Texts are kept by what they were written from, grammars and refusals by their text,
   all with the vocabulary's fingerprint in the key, so one cache serves several models. A text is compiled once at a
   time; whoever else needs it waits. A refusal by the compiler's time limit alone is not kept: another try may work.
   Errors begin with the request's field and give it in `param`.

A grammar's text ends with the token that ends the reply, except for `one_call`, which ends with the call. With one
call allowed it goes on to the end of the reply, so that no second one can follow.

## The GBNF dialect

The text the compilers write and `compile_gbnf` reads. It is llama.cpp's GBNF format (its `grammars/README.md`
describes it) plus token terminals and state loops:

- `name ::= expression` defines a rule; names are `[a-zA-Z0-9_-]+`; `root` is where matching starts. A rule may span
  lines; a new rule starts at a line `name ::=`. `#` starts a comment to the end of the line.
- Expressions: sequences by juxtaposition, alternatives with `|`, grouping `( ... )`, repetition `?`, `*`, `+`,
  `{m}`, `{m,}`, `{m,n}`.
- `"..."`: literal text as UTF-8 bytes; escapes `\n \r \t \\ \" \[ \] \- \^ \xHH \uHHHH \UHHHHHHHH`. `\xHH`,
  `\uHHHH` and `\UHHHHHHHH` are code points, written as their UTF-8 bytes: `\xE9` is the two bytes C3 A9, the same as
  `\u00E9`, never the single byte E9 (llama.cpp reads it the same way). There is no way to write a byte that is not
  part of a whole UTF-8 character. A surrogate (U+D800 to U+DFFF) in a string is an error.
- `[...]`: one Unicode character (all the bytes of its UTF-8 form) in the set; ranges `a-z`, the same escapes (`\]`,
  `\-` and `\^` for those characters themselves), `[^...]` for the complement (any valid UTF-8 character not listed).
  Surrogates are taken out of ranges. `.`: any valid UTF-8 character.
- `<[ID]>`: exactly the control token with id ID. Text terminals match the bytes of text tokens only; a control token is never
  matched by text.
- No left recursion (`a ::= a "x"` is an error); right recursion and nesting are fine (JSON's arrays and objects).
- State loops (the tool-call guard writes them, "Tool calls"): `@{m,n} s` (also `@{m}`, `@{m,}`) runs m..n
  *rounds* through *state rules*, starting in rule `s`. A state rule's alternatives are rounds, `text @t` (read the
  text, count a round, go on in state rule `t`), and ways out: any alternative without a marker, the text after the
  last round, allowed once m rounds are done (`""` for none). The matcher counts the rounds whatever the number of
  states, as it counts `x{m,n}`, the state loop of one state with the round `x @s` and the way out `""`. A state rule
  is reached through `@` only (never called by name, never `root`); a marker stands only last in a state rule's
  alternative; every state a loop can reach has a round, none of which may read nothing, and a way out that can
  match, so no count within the bounds can strand a text (errors name the state rule).

A token is allowed when its bytes, appended to the text so far, keep the text a prefix of some sentence of the
grammar; a token may run across terminals and rules.

## The engine

`compile_gbnf` runs three steps; a state then walks the result.

1. **Parse** (`gbnf_parse`): recursive descent to a syntax tree. Errors carry line and column: undefined rule, rule
   defined twice, no `root`, unterminated string or class, unbalanced parentheses, unknown escape, bad bounds
   (`{m,n}` up to 100,000), `<[ID]>` of a token that is no control token, `@` without a name.
2. **Automaton** (`gbnf_fsm`): one byte-level automaton per rule, with edges that call rules (push), edges for control
   tokens and final nodes (pop). Classes become UTF-8 byte-range sequences, so a class always matches whole
   characters, while a token may end or start in the middle of one. Checks: left recursion (a rule that reaches
   itself before reading a byte, also through rules that can match nothing; the error names the path) and rules that
   match no text. Rules that do not recurse are inlined into their callers when used once, or when they are narrow
   and small (up to 256 NFA states). A *broad* rule (a loop over a class of 16 or more characters, such as a JSON
   string) used more than once stays a rule, so its masks are computed once and not at every place it is used. So
   does a rule used more than once whose every use sits at the end of its caller (where the caller only ends after
   it), and one that is itself such a chain: copying those copies whole lattices, such as the guard's ("Tool calls").
   A call whose return only ends the caller is a *tail call*: it takes the caller's frame instead of pushing one, so
   mutual right recursion (`a ::= "x" b`, `b ::= "y" a?`) keeps a flat stack, as a rule's call to itself at its end
   does. **Counted repetitions** `x{m,n}` with n of 8 or more (or `x{m,}` with m of 8 or more), where x
   cannot match nothing, become a loop: x is built once as a rule of its own, and the stack frame that calls it holds
   the count. So `[^"\\]{0,1000}` is 14 nodes, not 8,004, and `("a"{1000}){1000}` compiles. Shorter repetitions
   are copied out. A **state loop** (any bounds) is the same loop with a *slot* per state rule it can reach: each
   distinct round (its text and the slot after it) is a body rule of its own, a frame holds the slot the running round
   leads to and the rounds done, and each slot has its own way out in the caller; every slot must be able to go on
   and to end. Subset construction makes each rule deterministic; nodes from which the rule cannot end are trimmed,
   so every stack the matcher keeps is a viable prefix. The next-node table holds 1 + the node in 16 bits (the
   largest table of a compiled grammar). Limits: 256K NFA states, 65,534 nodes and loop counts up to 2^30 over
   all slots ("grammar too large"), 100M units of automaton work ("grammar too expensive").
3. **Masks** (`gbnf_mask`): the vocabulary is a trie, built once per loaded model and shared by all its
   grammars. For every node that takes bytes, one walk of the trie from that node on an
   unknown stack sorts each text token into one of three kinds. *Allowed in every context*: it can be read to its end
   inside the node's rule, or through the rules it calls. *Stack-dependent*: it only survives by ending the rule and
   going on in some caller. These go in a short list per node. *Never allowed*: the rest. Inside a loop's body a
   token that runs past the body's end goes on into the rounds of the slot the body leads to (for a state loop, the
   next state rule's), or out through that slot's way out once the count allows:
   the walk marks such tokens by the number of further rounds they need, and those that need d rounds and nothing
   else go in an *up* list for d (allowed when the frame's count leaves d rounds). Only tokens that also depend on
   leaving the loop, or on the caller, are stack-dependent. A mask is stored as an id list, a complement list or a
   bitset, whichever is smallest; identical masks and up lists are stored once; a mask of over 1,024 ids that
   differs in at most a quarter of them from one of the 4 largest masks before it is stored as that difference. The
   walks run in parallel, with as many threads as the estimated work pays for. Where walking is costly (estimated
   over 8M trie steps), nodes that agree on every string as long as the longest token share one walk
   (Moore's partition refinement, cut off after as many rounds). All walks together may take 2,000M units, trie steps
   and the closure steps through calls and returns ("grammar too expensive"), and the whole compile 1.5 s
   (`BuildOptions::max_ms`, checked in both steps): a grammar too costly for the engine is refused in about a second
   and a half at most, with that message.
   `CompileStats::timed_out` marks a refusal by the time limit alone, which a busy machine can cause: the
   cache keeps every other refusal and compiles such a text again.
4. **The state** (`gbnf_state`): the set of configurations (node, stack). Stacks are interned as shared frames, so equal
   stacks have equal ids and comparing two sets is cheap.
   - `accept` steps every configuration by the token's bytes (or by its control-token edge), then follows calls and
     returns.
   - `rollback` moves back in a ring that holds the last `kMaxRollback` + 2 sets, so it costs O(1).
   - `fill` ORs the masks of the configurations' nodes and adds the control tokens their nodes have edges for. In a
     loop's body the frame's count decides how much of the up lists joins the mask (written as the shorter of the
     sure part plus the lists, or the whole mask minus the rest). Only the stack-dependent tokens are checked
     against the real stacks, and tokens with a common prefix share those steps. The result is a list when every
     node's mask is a short list, and bits otherwise. The last 4 fills are cached by configuration set, so the fill
     after a rollback and re-accept finds its result there.

`rollback` past what is kept rolls back what is kept (`kMaxRollback`, 160 tokens). `fill` in list form leaves `bits`
alone. A state keeps its grammar alive, a grammar its vocabulary.

With a vocabulary of a quarter of a million tokens on 20 cores: the trie takes about 70 ms once; a schema of a few
properties compiles in 5-15 ms, one with dates and patterns in 40, ten tools in 150; a `fill` along a text takes 0.3 us in
the median and 10-40 at the 99th percentile, an `accept` 0.2.

What it costs most, and what to know when changing it:

- A counted string inside a call is a state loop with two bodies that read most of the vocabulary, 25-50 ms each on one
  core. The frame's count changes with every token, so the cache of recent fills does not help there.
- A rule used more than once at its callers' ends stays a rule, so tokens that read past its end depend on the stack.
- The interned frames of a state are freed with it; they grow with the nesting its text reaches.
- The estimate that picks the number of threads is an upper bound and can be far off; that costs only idle threads.

## JSON schemas (json_schema.h)

`schema_rules` writes one rule per schema node that needs one: the value's rule is the given name, helpers are
`name-*`, shared pieces (white space, any string, any value) once per name. `$ref` targets become named rules, so
recursive schemas work.

### Keywords

| Keyword | How |
|---|---|
| `type` (a name or a list) | alternatives; without `type` the other keywords say which types (object, array, string, number), else any |
| `enum`, `const` | the listed values as literals, filtered by `type` and the string and number keywords; equal by value |
| `properties`, `required` | members in the schema's order, required ones always, optional ones may be left out (in order) |
| `additionalProperties` | `false`: only declared keys; absent, `true` or a schema: more members after the declared ones, keys none of the declared |
| `items`, `prefixItems`, `additionalItems` | the 2020-12 forms and the older list form of `items` |
| `minItems`, `maxItems` | exact (up to 1000) |
| `minLength`, `maxLength` | exact, in code points; beside `pattern` / `format` see "Patterns" |
| `pattern` | the subset below |
| `format` | the formats below |
| `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum` | exact decimal bounds (also draft-04's boolean `exclusive*`) |
| `multipleOf` | integers: any rational step (`0.5` -> every integer, `1.5` -> multiples of 3) up to c x 10^k with c <= 100; numbers: an integer step, or a power of ten (`0.01`: at most 2 fraction digits) |
| `anyOf`, `oneOf` | alternatives (`oneOf` as `anyOf`: a grammar cannot count matches; branches that overlap let a value match two) |
| `allOf` | merged into one schema: types, enums, properties (each key's schemas from every member), required, items, the tightest bounds; `anyOf` inside or beside it distributed (at most 64 branches) |
| `$ref` | `#`, `#/...` JSON pointers (`~0 ~1 %XX`), into `$defs`, `definitions` or anywhere; siblings of `$ref` apply too |
| `nullable` | adds null (OpenAPI) |
| `uniqueItems` | `false` only |
| `minProperties`, `maxProperties` | only where `required` / `properties` already decide them |

Not supported (an error with strict, left out without): `not`, `if` / `then` / `else`, `dependentRequired`,
`dependentSchemas`, `dependencies`, `patternProperties`, `propertyNames`, `unevaluatedProperties`, `unevaluatedItems`,
`contains`, `minContains`, `maxContains`, `$dynamicRef`, `$recursiveRef`, `uniqueItems: true`, `$ref` to another
document or by anchor, `multipleOf` beyond the above, formats not listed below, pattern features outside the subset.
Keywords not named here (`title`, `description`, `default`, `examples`, `$schema`, `$id`, `$comment`, ...) are
annotations and ignored.

Strict (`SchemaOptions::strict`, the default) means the grammar allows exactly what the schema allows, up to the
narrowings named in this section; anything it cannot hold to is an error that names the place:
`#/properties/when/format: format "idn-email" is not supported`. Without strict the unsupported parts are left out
and the grammar is looser there. Invalid schemas are errors either way, and so are schemas that allow no value
(`"minLength": 5, "maxLength": 2`; a required property `false`) or only an infinite one, and left recursion
(`{"$ref": "#"}`, `{"anyOf": [{"$ref": "#"}, ...]}`).

### White space

Between JSON tokens: nothing, one space, or a line break and up to 40 spaces or tabs; after `{ [ , :` and before
`} ]`, never before `,` or `:`. So `json.dumps` with its default separators, compact separators and `indent=2` up to 20
levels deep all fit; long runs of white space do not (they cost tokens and could run on forever). A whole answer
(`response_format_gbnf`) has up to 4 spaces, tabs or line breaks before and after the value, then the token that ends the reply.

### Strings

Unconstrained strings take any JSON spelling (every escape). Strings with `pattern`, `format`, lengths or as enum
values take one spelling per character: as it is, except `"` `\` and controls, which take `\"` `\\` `\b \f \n \r \t`
or `\u00XX` (either case). A `\u` escape of a surrogate is only allowed as a pair (the JSON reader refuses lone ones);
a pair is one character for lengths.

### Patterns

ECMAScript syntax, matched as JSON Schema says (anywhere in the string unless anchored) and by code points (as with
the `u` flag):

- literals; escapes `\d \D \w \W \s \S` (ECMAScript's sets: `\s` includes U+00A0, U+2028, U+FEFF, ...), `\t \n \r \v
  \f \0`, `\cX`, `\xHH`, `\uHHHH` (with a following low surrogate escape: one character), `\u{H...}`, and `\` before
  any other punctuation;
- classes `[...]`, `[^...]` with ranges and the class escapes (`\b` in a class: backspace); `.` (anything but
  `\n \r` U+2028 U+2029);
- groups `( )`, `(?: )`, `(?<name> )`; alternation `|`; quantifiers `* + ? {n} {n,} {n,m}` (lazy forms the same:
  a grammar has no preference), counts up to 100000;
- `^` and `$` at the start and end of a top-level alternative (also of a group that is a whole alternative).

Not supported: look-ahead and look-behind, back references, `\b` / `\B` word boundaries, `\p{...}`, octal escapes,
anchors inside the pattern, flags. Where `minLength` / `maxLength` stand beside a pattern or format they are kept when
the pattern already keeps them, or when every alternative is anchored at both ends and has one part of varying length
that is a repeated character class (`^[a-z0-9_]+$`, `^id-[0-9]*$`): that part's count is narrowed. Otherwise strict
refuses the schema (`format: email` with `maxLength` is one such case).

### Formats

Each format is a pattern of the subset (schema_regex.cpp), anchored:

| Format | Written as |
|---|---|
| `date` | `YYYY-MM-DD` with the month's days, February 29 in leap years only |
| `time` | `HH:MM:SS`, optional `.` and 1-9 digits, then `Z` or `+HH:MM` / `-HH:MM` (no leap second, upper case `Z`) |
| `date-time` | date `T` time |
| `duration` | ISO 8601 as RFC 3339 appendix A (`P1Y2M3DT4H5M6S`, `P3W`), numbers of 1-9 digits |
| `email` | dot-atom local part `@` hostname (no quoted local parts, no IP literals) |
| `hostname` | labels of letters, digits, `-` (not at either end), the first up to 63 characters, up to 6 more of up to 30 (at most 249 characters) |
| `ipv4` | dotted quad, 0-255, no leading zeros |
| `ipv6` | every RFC 4291 form, `::` and an embedded IPv4 tail included |
| `uuid` | 8-4-4-4-12 hex digits, either case |
| `uri`, `uri-reference` | RFC 3986 (scheme, authority with IPv6 literals, paths, query, fragment, percent escapes) |
| `json-pointer`, `relative-json-pointer` | RFC 6901 and its relative form |

Not supported: `idn-email`, `idn-hostname`, `iri`, `iri-reference`, `uri-template`, `regex` and any other name.

### Numbers

Unbounded numbers: JSON's syntax with at most 2 exponent digits (the reader refuses numbers outside the doubles;
`1e99` is fine). Unbounded integers: any length. Bounded numbers are written without an exponent; bounds are exact
decimals of any size (`0.1` is one tenth, not the nearest double), integers by digit ranges, multiples of a step by
remainder tables. `-0` is not written where there is a bound. A reader that turns numbers into doubles can see a
value within about 1e-16 of an exclusive bound as equal to it (17 or more significant digits).

### Limits

`minLength` above 10000 and `minItems` above 1000 are refused with strict; larger `maxLength` / `maxItems` are not
counted (no upper limit), so counted repetitions in the text go up to `{0,10000}` and `{0,999}` (pattern counts up to
100000). Duplicate keys among additional members are not prevented (the reader keeps the last). Schema nesting while
compiling: 200. Unanchored patterns (`"pattern": "api"`) and overlapping `anyOf` branches make ambiguous grammars:
the text allows several derivations, which the matcher has to carry along.

## Tool calls

A call is written as `nibbler::CallFormat` says: `open`, `before_name` NAME `after_name`, the arguments, `end`, `close`.
The texts are split by the front into bytes and control tokens, each matched as what it is. NAME is one of the offered
tools; of several with one name the last counts. A name that holds what begins `after_name` cannot be written: an error
for a strict tool, otherwise the tool is left out.

**Arguments as one JSON object** (`Arguments::json`): a strict tool's are exactly what its schema allows by the rules above;
a schema without `type` means an object, one with another type is an error, no schema means `{}`. Any other tool takes any
JSON object. A reader finds the end of the object by itself, so nothing is kept out of its strings.

**Arguments as blocks** (`Arguments::blocks`), `before_key` KEY `after_key` VALUE `after_value` for each:

- A strict tool's: its `properties` in schema order, required ones always, optional ones may be left out, no other keys
  (also when `additionalProperties` would allow them). A parameter that `text_kinds` calls text is written raw (no quotes, no
  escapes) and must be one of the strings the schema allows, or `null` where null is a type; any other is the JSON its
  schema allows. A parameter that takes other types beside strings is written as its strings only. On the parameter
  object itself `anyOf`, `oneOf`, `allOf`, `$ref`, `not`, `if`, `enum`, `const`, `minProperties`, `maxProperties`,
  `patternProperties`, `propertyNames`, `dependent*` and `unevaluatedProperties` are errors, and so are required names
  without a schema in `properties` and two names that differ only in the white space around them.
- Any other tool's: any number of blocks with keys of up to 128 characters and any text as value.
- **Tags.** A value ends where a reader finds `after_value` or `end`, wherever that is. So no value, raw or JSON, contains
  either of these texts, taken without the white space around them (`CallSyntax::tags`); a text with a control token in it
  needs no care, because text never spells that token. Everything else is free, the beginnings of a tag too. This
  works for tags that begin with one and the same punctuation character that stands nowhere else in them and means
  nothing in JSON's syntax (such as `<`). A format with other tags is refused (`CallSyntax::problem`).
- Free text: the tags' first character only where it does not go on to complete a tag. JSON strings may also spell it as
  an escape; additional keys of objects always do.
- Constrained text (a pattern, a format, lengths; `schema_guard`): the pattern is walked together with the automaton of the
  tags' prefixes. A part that cannot begin a tag, entered with none begun, is the plain pattern; elsewhere each node is
  written once per state of that automaton. A counted repetition whose body can begin a tag is a state loop: a rule per
  state, the matcher keeps the count, so a length costs nothing. Raw text leaves out the character that would complete a
  tag (a pattern whose every text holds one is an error); a JSON string writes it as `\u00XX`.
- What is left as a rule per copy and state is held to `kStringBudget` and `kGrammarBudget`; past them the tags are cut to
  fewer characters, which needs fewer states and keeps out a little more.

A model with `CallFormat::open` -1 cannot be held to schemas in its calls: a plan that needs it fails with a sentence.

## Tests (tests/grammar)

They need no model: `test_model` has vocabularies made from the tests' own texts and three call formats.

- `gbnf_tests`: the engine against a slow matcher that walks the syntax tree (`gbnf_ref.h`): every mask over all ids along
  random walks, rollback, refused tokens, errors, speed.
- `schema_tests`: the schema compiler against an Earley parser (`gbnf_oracle`) and a validator (`schema_check`), over the
  schemas in `schemas/` (written by `make_corpus.py`), number ranges, patterns, formats, tags; `golden/` has the exact texts of
  five. `--update-goldens` writes them again.
- `call_grammar_tests`: calls drawn from the grammars, read back by a reader of its own; values made of almost-tags.
- `grammar_cross_tests`: the engine against the Earley parser on every grammar the server writes, all ids at every state.
- `structured_tests`: formats, plans, texts, the cache.
