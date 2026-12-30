# The dashboard

`dashboard.html` is the page at `/` and `/dashboard`: one file of HTML, CSS and JavaScript that loads nothing else. The
build turns it into a header (`embed.cmake`), `dashboard_page()` gives out its bytes, and `kDashboardPolicy` is the
policy to send with it. The page itself needs no API key: it holds no data, asks for the key when a route wants one,
keeps it in the browser and sends it with every request.

| It shows | from | every |
| --- | --- | --- |
| speeds, finished requests | `/metrics` | 1.5 s |
| slots | `/slots` | 1.5 s |
| models, with a button to load and unload (`POST /models/load`, `/models/unload`) | `/api/models` | 1.5 s |
| agents; one agent's task, thinking, answer and calls | `/api/agents`, `/api/agents/detail` | 3 s; 1.5 s while open |
| experts, while they are shown and the loaded model has the ability `routes` | `/api/routes` | 0.2 s |
| whether a key is needed, the build | `/health`, `/props` | 30 s |

While the page is in the background it asks every 10 s. A route that answers with an error has nothing to show, for
example `/slots` while no model is loaded; only a server that does not answer at all counts as unreachable. `/metrics` is
read before `/slots`: the speeds are the totals plus what the running requests have done, and in that order a request
that ends in between is counted once.

**Texts are not to be trusted.** Prompts, replies, names and errors come from clients and models. All HTML is made with
`` html`...` ``, which escapes every value, and written by `setHtml()`, which takes nothing else. Attributes stand in
double quotes. `watch_tests` checks that there is no other way.
