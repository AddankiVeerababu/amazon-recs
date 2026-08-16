# EDA & Pipeline Notes — Running Log

Findings, bugs, and design decisions discovered while building, documented
as they happen. This is a project asset, not a cleanup log — it shows the
real debugging process, not just the polished result.

---

## Finding 1: `rating` column loaded as string, not numeric

**Date found:** Step 11-12 of the build, right after first successful dataset download.

**What happened:** The raw Hugging Face dataset
(`McAuley-Lab/Amazon-Reviews-2023`, config `5core_rating_only_Movies_and_TV`)
stores the `rating` field as a **string** (`'5.0'`, `'4.0'`, etc.), not a
float, despite it being numeric data. Confirmed via:
```python
type(df['rating'].iloc[0])  # -> <class 'str'>
```

**Why it matters:** Calling `.mean()` on a string column doesn't fail
cleanly — it silently attempts string concatenation instead of numeric
addition internally, which on 7.4M rows manifests as the process
appearing to hang rather than throwing an immediate, obvious error. This
is worse than a crash: a hang looks like the system is "working," and in
a production pipeline this kind of silent-slow-failure can burn significant
time/compute before anyone notices something is wrong.

**Fix applied:** Explicit cast: `df['rating'] = df['rating'].astype(float)`.
Verified result: dtype becomes `float64`, mean = 4.2510 across all 7,441,129
rows — consistent with the well-known pattern that online review platforms
skew heavily toward positive ratings.

**Design decision — where the fix lives:** Deliberately did NOT put this
cast inside `ingest.py`. Kept `data/raw/` genuinely raw (byte-for-byte what
came from the source), and the type-casting/cleaning logic will live in a
separate `validate.py` / `preprocess.py` stage instead. Reasoning: if a bug
appears downstream later, being able to point at "the raw data was
untouched, so the bug is in our transformation logic" (or vice versa) is
only possible if ingestion and cleaning are kept as separate, single-purpose
stages. This mirrors the standard raw → staging → marts separation used in
real data warehouses (e.g. dbt's layering convention).

**What a more mature fix would add:** A formal Pandera schema check that
asserts `rating` is numeric and in range [1.0, 5.0] *before* any
downstream step runs, so this kind of issue is caught immediately and
loudly (a clear validation error) rather than being discovered by hand,
as happened here. This is exactly what `src/data/validate.py` (next step)
is for.

---

## Finding 2: `timestamp` is also a string, not an integer

**Date found:** Step 13 of the build, while double-checking column types
before writing the validation schema.

**What happened:** Same pattern as Finding 1. `timestamp` prints as
`1146713492000` (looks like a Unix millisecond timestamp) but
`type(df['timestamp'].iloc[0])` confirms it's actually a Python `str`,
not an `int`.

**Why it matters:** Any date-based operations (converting to a real
datetime, filtering by date range, computing "days since review",
time-based train/test splits) would fail or misbehave on string-typed
timestamps the same way `rating.mean()` did. Caught this proactively by
checking rather than assuming — a good habit reinforced by Finding 1.

**Fix:** Same approach as `rating` — cast in the validation/preprocessing
stage, not in `ingest.py`. Will convert to a proper pandas `datetime64`
type (via `pd.to_datetime(df['timestamp'].astype('int64'), unit='ms')`)
once we reach the preprocessing step, not just a plain float cast, since
this needs to become an actual usable date, not just a number.

**Pattern observed:** The entire raw dataset from this Hugging Face source
appears to load all columns as strings regardless of their true type
(`user_id` and `parent_asin` being strings is correct and expected — but
`rating` and `timestamp` should not be). This suggests the schema loading
behavior of this particular Hugging Face dataset config treats everything
as text by default. Worth checking if a different loading method (e.g.
specifying `features=` explicitly) avoids this — noted as a possible
improvement, not fixed for now since our validate/preprocess split handles
it fine either way.

---
## Finding 3: pandera top-level import is deprecated

**Date found:** Right after first successful validation run.

**What happened:** `import pandera as pa` produced a `FutureWarning`
saying pandas-specific imports from the top-level `pandera` module will
be removed in a future release; the recommended import is
`import pandera.pandas as pa`.

**Why it matters:** pandera now supports multiple dataframe libraries
(pandas, polars, pyspark), so the top-level namespace is being reserved
for library-agnostic code. Using the old import would break silently
whenever pandera eventually removes the deprecated aliases -- same class
of problem as the pandera/numpy 2.0 issue (Finding shown by the
np.string_ error), just caught proactively via a warning instead of a
hard crash.

**Fix applied:** Switched to `import pandera.pandas as pa` and
`from pandera.pandas import Column, Check, DataFrameSchema`.

---

## Finding 4: Item metadata is genuinely nested and semi-structured

**Date found:** Step 22-24, first real inspection of the metadata table.

**What happened:** Three separate structural issues confirmed by direct inspection:

1. **`images` is a dict of arrays**, not a scalar value:
   `{"hi_res": array([...]), "large": array([...]), "thumb": array([...]), "variant": array(["MAIN"])}`
   - multiple image resolutions per item, each a variable-length array.

2. **`categories` is an array of strings**, not a scalar:
   `array(["Comedy", "Drama", "Arts, Entertainment, and Culture", "Music Videos and Concerts"])`
   - an item can belong to a variable number of categories.

3. **`details` is a STRING containing JSON text**, not a dict/object:
   `{"Content advisory": [...], "Audio languages": [...], "Directors": [...]}`
   - this is doubly nested: a string field that itself encodes a nested
   JSON structure with variable keys per item.

**Why it matters:** None of these three fields map cleanly onto flat
relational (SQL) columns without either (a) exploding them into several
normalized child tables with variable-length joins, or (b) storing them
as JSON blobs and losing queryability. This is the concrete,
evidence-based justification for using MongoDB for the item metadata
store, rather than forcing it into PostgreSQL rows.

**Also found -- near-useless columns:**
- bought_together: 100.0% null -- drop candidate
- author: 99.986% null -- drop candidate
- subtitle: 98.55% null -- drop candidate
- store, title, features, description, categories: ~42% null each --
  keep with explicit missingness handling

---

## Finding 5: price nulls are disguised as the string "None"

**Date found:** Step 25, while sanity-checking the suspiciously perfect
0% null rate on the price column.

**What happened:** pandas isnull().mean() reported price as 0% missing.
Direct inspection with value_counts() showed the single most common
value is the literal string "None", appearing 484,269 times (64.7% of
all 748,224 rows). This is a string that merely looks like a missing
value marker -- it is not recognized by pandas isnull(), so the earlier
null-rate summary was silently wrong for this column.

**Why it matters:** Third occurrence of the same underlying bug pattern
in this dataset (after rating and timestamp being stored as numeric-
looking strings): values that appear to be one type (missing / numeric)
are actually stored as plain text. Trusting isnull() alone would have
shipped a pipeline believing price was fully complete when it is
actually two-thirds missing.

**Fix (planned for preprocessing step):** Explicitly replace the string
"None" with real NaN before any null-rate analysis or numeric casting:
df["price"] = df["price"].replace("None", pd.NA), then cast to float.

**Broader pattern now confirmed across this dataset:** Never trust
isnull() or dtype output at face value on this source -- always inspect
actual unique values first. This is now a standing rule for the rest of
this project's preprocessing work.

---

## Finding 6: Review volume decline after ~2015 is a 5-core filtering artifact, not real behavior

**Date found:** Step 37, while investigating a sharp drop in ratings
volume after a 2015 peak in the "Ratings Volume Over Time" chart.

**What happened:** The chart shows ratings volume rising steadily,
peaking hard around 2015, then declining to well under half that peak
by 2018-2023 -- despite the dataset''s actual date range running all
the way to 2023-09-07 (confirmed via ratings["timestamp"].min()/max()).
Since the data extends close to the present, a simple "snapshot cutoff"
explanation does not fit.

**Diagnosis:** The far more likely explanation is right-censoring bias
inherent to 5-core filtering. The 5-core subset only keeps users/items
with 5+ total interactions, computed over the entire dataset history.
A review from a recent user or a recently-listed item needs time to
accumulate 5+ interactions before it survives the filter -- so recent
activity is systematically underrepresented relative to older activity,
independent of whether real-world review volume actually declined.

**Why it matters:** This directly affects the planned temporal
train/test split for the recommender model. The "future" test period
will look artificially data-sparse because of this filtering artifact,
not because user behavior genuinely dried up. Need to account for this
when interpreting model evaluation metrics on the most recent time
slice -- low volume there is partly a filtering artifact, not purely a
signal of model performance.

**Not fixed / not fixable at this stage:** This is a property of the
publicly released 5-core dataset itself, not something correctable in
our pipeline without re-deriving the k-core filter from raw unfiltered
data (which is out of scope). Documenting as a known, understood
limitation rather than treating it as a data quality bug.

---

## Finding 8: details field has inconsistent value types per key -- cannot be a native struct column

**Date found:** Preprocessing step, while serializing cleaned metadata to Parquet.

**What happened:** pyarrow raised "cannot mix list and non-list,
non-null values" when writing details_parsed as a live Python dict
column. First hypothesis (the 12 rows where details == "null" literally)
was tested and fixed, but the same error persisted -- proving that
hypothesis was incomplete, not wrong outright.

**Real root cause, found by direct inspection:** Parsed all 748,224
details JSON strings and checked the Python type of every value under
every key across all rows. Of 373 unique keys, 3 (Subtitles, Producers,
Studio) have inconsistent types -- sometimes a plain string, sometimes
a list of strings, for the same key across different items. Pyarrow
requires one consistent type per column when converting a dict column
to a native struct type, so this inconsistency is a hard blocker for
native storage, not a bug in our code.

**Why it matters (design decision):** This is the same underlying
reason the project plans to use MongoDB for item metadata rather than
forcing it into rigid relational/columnar types -- and now it is
concrete, evidence-based (3 specific named keys with proof), not a
theoretical justification.

**Fix applied:** details_parsed is stored as a clean, re-serialized
JSON STRING (via json.dumps), not a live dict/struct. Fully usable --
call json.loads() on it when the nested structure is actually needed
(e.g. when loading into MongoDB later) -- but Parquet never has to
infer a rigid schema for data that is inherently variable-shaped.

**Process note:** Also hit a "the file wasn''t actually saved" gotcha
here (a repeat of an earlier issue) -- confirmed with Select-String
that a Set-Content call had silently not landed the intended code
before assuming the fix logic itself was wrong. Verifying the actual
file contents before re-running a multi-minute pipeline saved
significant time versus debugging blind.

---

## Finding 9: Port 5432 conflict between Docker Postgres and a native Windows Postgres install

**Date found:** Setting up PostgreSQL via Docker Compose, first connectivity test.

**What happened:** python sqlalchemy connection to localhost:5432 failed
with "password authentication failed for user recs_user", despite the
Docker container being confirmed up and its environment variables
confirmed correct (recs_user / recs_password / amazon_recs).

**Diagnosis process:**
1. Ruled out a stale Docker volume by checking container startup logs --
   confirmed a genuinely fresh initdb run, not leftover old credentials.
2. Tested authentication from INSIDE the container via psql -- connected
   with no password prompt (Postgres trust auth on local Unix socket),
   which proved the account exists but did not prove the password was
   correct over a real network connection.
3. Checked netstat -ano | findstr :5432 and found TWO separate processes
   both listening on port 5432: postgres.exe (PID 8092, a native Windows
   Postgres service, likely bundled with Anaconda) and
   com.docker.backend.exe (PID 11180, our Docker container).

**Root cause:** A native, non-Docker Postgres installation was already
bound to port 5432 on Windows. Connections to localhost:5432 were
non-deterministically reaching that native install instead of the Docker
container -- and the native install has no recs_user account, hence the
auth failure. The Docker container itself was correctly configured the
entire time.

**Fix applied:** Remapped the Docker container to host port 5433 instead
of fighting over 5432 (docker-compose.yml: "5433:5432"). Avoids needing
to identify, stop, or uninstall the native Postgres service, which may
be a dependency of something else (e.g. Anaconda) that should not be
touched carelessly.

**Why it matters:** Port conflicts between a native service and a
Docker container are a common real-world infrastructure issue --
Docker does not warn you if a host port is already in use by something
outside Docker; the container binds successfully and traffic gets
misrouted silently. netstat + tasklist (or on Linux, lsof -i :PORT) is
the standard diagnostic pattern for this class of problem.

---

## Finding 10: numpy.ndarray vs list -- isinstance() check silently failed for ALL rows

**Date found:** Loading dim_user into Postgres, sanity-checking the
top 5 power users and finding every single one had a blank favorite_genre.

**What happened:** get_first_genre() (originally inline logic) checked
isinstance(genres, list) before indexing into it. A direct query showed
100% of all 657,203 users had favorite_genre = NULL -- far too high to
be explained by genuine data sparsity (only ~68% of items lack a genre,
not 100% of users'' top picks).

**Root cause, confirmed by direct inspection:** Parquet round-trips
Python list objects into numpy.ndarray on reload via pandas/pyarrow.
Confirmed directly: type(metadata["genres"].iloc[i]) is
<class ''numpy.ndarray''>, and isinstance(that_array, list) is False.
The isinstance check silently failed for every row, causing the
function to always return None regardless of whether real genre data
was present.

**Why it matters:** This is a subtle, easy-to-miss bug class --
Python''s list and numpy.ndarray behave similarly (both are iterable,
indexable, support len()) but are NOT type-compatible with isinstance()
checks against list. Code that "looks correct" and doesn''t error can
silently produce wrong results for 100% of rows. Verifying an actual
downstream number (the null rate) rather than just "no exception was
raised" is what caught this.

**Fix applied:** Replaced the isinstance(genres, list) check with a
direct len(genres) == 0 check, which works correctly for both plain
Python lists and numpy arrays. After the fix, null favorite_genre rate
dropped from 100% to 75.36% -- a believable number given ~68% of items
lack a recognized genre at the item level (Finding 4/7), with the
remaining gap explained by this being a per-user top-pick statistic,
not a flat per-item average.

**Broader lesson:** Confirmed the standing rule from Finding 5 --
always verify real output values (a null-rate query, a sample row),
never trust "the code ran without error" as proof of correctness.

---

## Finding 11: dbt init captured a corrupted password from masked terminal input

**Date found:** First dbt debug run, right after dbt init.

**What happened:** dbt init prompts for the Postgres password using
masked/hidden input (pass (dev password):). dbt debug then failed with
"password authentication failed for user recs_user" -- the same error
message as the earlier port-conflict issue (Finding 9), but this time
the port (5433) was already confirmed correct via a direct Python test,
so the cause had to be different.

**Diagnosis:** Inspected the actual saved profile at
C:\Users\VeeraBabu\.dbt\profiles.yml and found pass: "\x16" -- a single
garbled control character, not the real password. The masked input
prompt captured something other than the intended keystrokes, likely
a terminal input-mode quirk specific to PowerShell''s handling of
hidden/masked prompts.

**Fix applied:** Directly edited profiles.yml to set the correct
plaintext password, bypassing the interactive masked-input prompt
entirely. Verified with dbt debug afterward -- Connection test: OK.

**Why it matters:** Same underlying lesson as Finding 5 and Finding
10 -- an error message ("password authentication failed") can have
multiple genuinely different root causes even when it looks identical
on the surface (wrong password vs. wrong port vs. corrupted input
capture). Cannot assume the same fix applies just because the error
text matches a previous finding -- always re-diagnose from the actual
current evidence.

---

## Finding 11: dbt init captured a corrupted password from masked terminal input

**Date found:** First dbt debug run, right after dbt init.

**What happened:** dbt init prompts for the Postgres password using
masked/hidden input (pass (dev password):). dbt debug then failed with
"password authentication failed for user recs_user" -- the same error
message as the earlier port-conflict issue (Finding 9), but this time
the port (5433) was already confirmed correct via a direct Python test,
so the cause had to be different.

**Diagnosis:** Inspected the actual saved profile at
C:\Users\VeeraBabu\.dbt\profiles.yml and found pass: "\x16" -- a single
garbled control character, not the real password. The masked input
prompt captured something other than the intended keystrokes, likely
a terminal input-mode quirk specific to PowerShell''s handling of
hidden/masked prompts.

**Fix applied:** Directly edited profiles.yml to set the correct
plaintext password, bypassing the interactive masked-input prompt
entirely. Verified with dbt debug afterward -- Connection test: OK.

**Why it matters:** Same underlying lesson as Finding 5 and Finding
10 -- an error message ("password authentication failed") can have
multiple genuinely different root causes even when it looks identical
on the surface (wrong password vs. wrong port vs. corrupted input
capture). Cannot assume the same fix applies just because the error
text matches a previous finding -- always re-diagnose from the actual
current evidence.

---

## Finding 12: PowerShell Set-Content -Encoding UTF8 adds a BOM that breaks SQL parsing

**Date found:** First dbt run, stg_ratings.sql.

**What happened:** dbt run failed with a Postgres syntax error:
syntax error at or near an invisible character, appearing directly
before the file''s first SQL comment.

**Root cause:** PowerShell 5.1''s Set-Content -Encoding UTF8 silently
prepends a UTF-8 Byte Order Mark (EF BB BF) to every file it writes.
This has been present in every file written this way throughout the
project (requirements.txt, preprocess.py, eda_notes.md itself, etc.)
but never caused a visible problem before now -- Python, Markdown
renderers, and even PowerShell''s own Get-Content are generally
tolerant of a leading BOM and silently ignore it. Postgres''s SQL
parser is not tolerant -- it treats the BOM as the first real token in
the file and fails immediately.

**Fix applied:** Switched to [System.IO.File]::WriteAllText() with an
explicitly-constructed New-Object System.Text.UTF8Encoding($false) --
the $false argument means "do not emit a BOM." Verified at the byte
level (not just visually) by reading the first 3 bytes of the saved
file and confirming they matched the real UTF-8 bytes for "-- "
(2D 2D 20) rather than the BOM signature (EF BB BF).

**Why it matters / going forward:** Every .sql file created for this
project from this point forward must use this BOM-free write method,
not Set-Content -Encoding UTF8. Python/YAML/Markdown files have been
technically carrying this same invisible BOM the whole project without
issue, so not retroactively fixing those -- only SQL files are a hard
requirement given Postgres''s strictness.

---

## Finding 13: SCD Type 2 verified working end-to-end (not just structurally correct)

**Date found:** After building dim_user_snapshot, deliberately testing
whether history preservation actually works, not just trusting the
table schema looked right.

**What was tested:** Took one specific user (7 ratings, activity_tier
=new), manually updated their raw dim_user row to simulate real growth
(num_ratings=25, activity_tier=casual), then re-ran dbt snapshot.

**Result, confirmed by direct query:** The user now has TWO rows in
dim_user_snapshot:
  Row 1: num_ratings=7, activity_tier=new,
         dbt_valid_from=17:19:24, dbt_valid_to=17:20:18 (closed)
  Row 2: num_ratings=25, activity_tier=casual,
         dbt_valid_from=17:20:18, dbt_valid_to=NULL (current)

**Why this matters:** Proves dbt''s check strategy snapshot genuinely
detects column-level changes and preserves history via INSERT, not
UPDATE -- the entire point of SCD2. A query filtering on a valid_from/
valid_to date range can now answer "what was this user''s profile on
date X," which a Type 1 (overwrite-only) dimension structurally cannot
answer regardless of how it looks on the surface.

**Process note:** Deliberately did not just trust that dbt_valid_from/
dbt_valid_to columns existing meant SCD2 was "working" -- ran an actual
change-and-reload test to prove the mechanism functions, consistent
with the standing rule (Finding 5, 10) of verifying real behavior over
trusting structure/absence-of-errors alone.

---

## Finding 14: bash operator precedence bug in custom Airflow startup command

**Date found:** First Airflow container startup, container exited with
code 1 twice in a row with an identical truncated migration log.

**What happened:** docker-compose.yml originally ran Airflow with a
custom bash chain:
  airflow db migrate && airflow users create ... || true && airflow webserver & airflow scheduler
The container consistently crashed with "You need to initialize the
database," despite db migrate appearing to start in the logs.

**Diagnosis:** Two consecutive identical failures ruled out a timing/
race-condition explanation (which would be expected to be somewhat
inconsistent). Re-reading the bash command revealed the real bug:
in bash, &&, ||, and & are left-to-right, equal-precedence operators.
The trailing & does not background only "airflow webserver" -- it
backgrounds the ENTIRE preceding chain, including airflow db migrate.
This meant airflow scheduler started in the foreground immediately,
racing against a database migration that was still running
asynchronously in the background -- guaranteeing scheduler would try
to connect before migration finished.

**Fix applied:** Replaced the custom bash chain with Airflow''s own
purpose-built command: standalone. This single command correctly
sequences db init -> admin user creation -> webserver + scheduler
startup, with no custom scripting needed. Confirmed working: container
stayed up, logs showed "Airflow is ready" and a generated admin
password, and http://localhost:8080 loaded and accepted login.

**Why it matters:** A genuinely subtle bug class -- the command LOOKED
like a reasonable "run migration, then create a user, then start both
services" sequence, but bash''s actual operator precedence rules made
it behave completely differently from what was intended. Worth knowing
this class of bug exists; also a good example of preferring a tool''s
own built-in orchestration (standalone) over hand-rolled shell
scripting when one exists for exactly the use case.

---

## Finding 15: Custom Airflow image dependency conflicts -- multi-round resolution

**Date found:** Building a custom Airflow Docker image to run our
project''s Python code as real Airflow tasks.

**What happened, in sequence:**
1. Installing our full Windows requirements.txt directly into the
   Airflow image caused SQLAlchemy 2.0.32 and pandas 3.0.5 to silently
   override Airflow''s own internal pinned versions (SQLAlchemy <2.0,
   pandas <2.2). This broke Airflow''s ORM models entirely --
   sqlalchemy.exc.ArgumentError on TaskInstance, container crash-looped.
2. Fix: install using Airflow''s official constraints file
   (--constraint https://.../constraints-2.9.3/constraints-3.11.txt),
   which tells pip which versions are safe alongside Airflow''s own
   dependencies.
3. This surfaced a new, cleaner error class: ResolutionImpossible,
   where OUR version floors (psycopg2-binary>=2.9.12, pandas>=2.2.3)
   directly conflicted with the constraint file''s exact pins. Fixed by
   removing version floors that existed only to solve a DIFFERENT
   problem (Windows Python 3.13 wheel availability) that does not apply
   inside this Python 3.11 Linux container.
4. Unpinning datasets entirely caused a 20+ minute pip backtracking
   search with no resolution -- too much freedom given to the resolver.
5. Final fix: installed datasets==2.20.0 with --no-deps (skipping its
   dependency resolution, since its core deps -- pandas, pyarrow, numpy
   -- are already present via Airflow''s base image), then explicitly
   installed its remaining small missing deps (huggingface-hub, xxhash,
   multiprocess, pyarrow-hotfix) in a separate step.

**Residual, accepted warning:** installing multiprocess pulled in
dill==0.4.1, which datasets 2.20.0''s metadata says it wants <0.3.9.
Verified directly that both import and function together without
error, and confirmed our actual usage (single-process load_dataset())
does not exercise the multiprocessing/pickling code path this pin
protects against. Documented as a known, verified-harmless warning
rather than either ignored or over-engineered away.

**Why this whole chain matters:** A genuine, realistic illustration of
why real production Airflow deployments often isolate task dependencies
per-task (e.g. KubernetesPodOperator, PythonVirtualenvOperator) rather
than installing every pipeline''s full dependency set into one shared
container -- this entire multi-hour debugging chain is the exact pain
that pattern exists to avoid.

---

## Finding 16: Two real bugs found only when actually executing tasks inside Airflow

**Date found:** First real attempt to run DAG tasks (not just parse the
DAG file or docker exec a plain python -c import test).

**Bug 1 -- ModuleNotFoundError: No module named src**
Manually testing `from src.data.ingest import run` via a plain
`docker exec ... python -c "..."` succeeded earlier (Steps 152, 174).
But the SAME import failed with ModuleNotFoundError when executed as a
real Airflow task via `airflow tasks run`/`airflow tasks test`. Root
cause: Airflow''s task execution does not necessarily use the same
working directory / sys.path as an interactive docker exec shell.
Fix: added `sys.path.insert(0, "/opt/airflow")` explicitly at the top
of the DAG file, rather than relying on ambient working-directory
behavior. Lesson: testing an import manually via docker exec is NOT
equivalent to testing how Airflow itself invokes that same code --
a real gap between "looks like it should work" and "actually verified
in the real execution path."

**Bug 2 -- TypeError: run() got an unexpected keyword argument stage**
The DAG called `validate.run(stage="raw")`, assuming a function
signature from an EARLIER version of validate.py (built during the
raw/features-stage split exploration, see earlier batches). The actual
current validate.py on disk has a simpler `run()` with no arguments,
validating both ratings and metadata together. The DAG was written
from memory/assumption about the function signature rather than
checked against the real current file -- caught only because we
actually executed the task rather than just visually reviewing the
DAG code. Fix: changed the DAG''s call to `run()` with no arguments,
matching the real current implementation.

**Why both matter together:** Neither bug was visible from `dbt run`
inside the container succeeding, nor from the DAG file parsing without
error, nor from manual python -c import tests. Both required actually
EXECUTING the task the way Airflow really does
(`airflow tasks test <dag> <task> <date>`) to surface. This is the
single strongest piece of evidence in this project for why "it runs
without an error" and "it actually works end to end" are different
claims requiring different verification -- consistent with, and a
capstone example of, the standing rule established since Finding 5.

---

## Finding 18: First real model comparison -- Item-KNN vs Popularity baseline

**Date found:** Second model evaluation run, after fixing an MLflow
metric-name validation error (@ character not allowed in metric names
-- fixed via .replace("@", "_at_") before logging, evaluation logic
itself untouched).

**Results (10% user sample, temporal split):**
| Model | Recall@10 | NDCG@10 | MAP@10 |
|---|---|---|---|
| Popularity | 0.000142 | 0.000115 | 0.000033 |
| Item-KNN | 0.001860 | 0.001702 | 0.001144 |

Item-KNN beats Popularity by ~13x (Recall@10), ~15x (NDCG@10), and
~35x (MAP@10).

**Why this matters:** Confirms both the evaluation harness and the
personalization approach are genuinely working -- the first model with
real per-user signal shows a large, consistent, explainable relative
improvement over the non-personalized floor (Finding 17). This is the
expected shape of results for a large-catalog recommender: absolute
scores stay small, but relative lift across models is the real,
honest signal to report.

---

## Finding 19: ALS vs Item-KNN -- sample size changes the winner, and why that matters for model selection

**Date found:** Comparing ALS against Item-KNN, first at 10% user
sample, then 30%, after ALS initially looked WORSE than Item-KNN.

**At 10% sample:** Item-KNN beat ALS on every metric (Recall@10:
0.00186 vs 0.00132, NDCG@10: 0.00170 vs 0.00079, MAP@10: 0.00114 vs
0.00031).

**At 30% sample:** ALS overtook Item-KNN on Recall@10 (0.00153 vs
0.00123) and Recall@20 (0.00299 vs 0.00168), while Item-KNN retained a
lead on NDCG@10 (0.00143 vs 0.00118) and MAP@10 (0.00066 vs 0.00052).

**Diagnosis:** Tested the hypothesis that matrix factorization (ALS)
needs more interaction data to learn good latent factors than
memory-based methods (Item-KNN), which use observed ratings more
directly without a compressed intermediate representation. Confirmed:
ALS''s relative standing genuinely improved as data volume tripled,
consistent with this being a real data-volume effect, not noise.

**Why this matters for model selection (not just curiosity):** The
result is genuinely mixed, not a clean win for either model -- ALS
finds MORE relevant items (better recall), Item-KNN ranks the items it
does find MORE accurately (better NDCG/MAP). This maps naturally onto
the planned two-stage production architecture: ALS as the stage-1
CANDIDATE GENERATOR (its job is recall -- cast a wide net) and a
downstream reranker (LightGBM or Two-Tower) as stage-2 (its job is
ranking precision -- order the candidates well). The two-stage design
isn''t just a scalability pattern, it''s also the right response to this
specific empirical result: no single model excels at both jobs
simultaneously here.

**Not yet resolved:** Full untuned ALS hyperparameters (factors=64,
regularization=0.01, iterations=15) were used throughout -- proper
hyperparameter tuning was not performed and is out of scope given time
constraints. Documented as a known limitation, not silently ignored.

---

## Finding 20: LightGBM ranker underperformed -- confirmed root cause via feature importance, not guessed

**Date found:** First full LightGBM evaluation -- scored only slightly
above the Popularity floor (Recall@10 0.00021 vs Popularity''s 0.00014),
well below Item-KNN (0.00186) and ALS (0.00132), despite LightGBM
having access to more "features" than either.

**Diagnosis:** Rather than assume the model was under-trained or
mistuned, pulled real feature_importances_ from the fitted model:
  item_avg_rating: 1946
  item_num_ratings: 1515
  user_avg_rating: 1501
  user_num_ratings: 1038
item_avg_rating + item_num_ratings alone account for ~58% of total
importance -- these two features are purely popularity-derived
(global item stats, identical for every user). Neither remaining
feature (user_num_ratings, user_avg_rating) captures anything about
THIS user''s affinity for THIS specific item -- they only describe how
active/generous a rater the user is in general.

**Root cause:** The feature set has no genuine user-item interaction
signal. The model effectively learned "recommend popular, well-rated
items, lightly adjusted by how generous a rater this user tends to
be" -- structurally similar to the Popularity baseline, which explains
the similar (weak) score. This is NOT a LightGBM/lambdarank
implementation problem -- the algorithm is working correctly on the
features it was given; the features themselves lack personalization
signal.

**Fix (next step):** Add a real interaction feature -- planned:
dot product of the item''s ALS latent factors and the user''s ALS
latent factors (reusing the already-trained ALS model as a feature
source for LightGBM, a standard "stacked model" pattern) -- giving
LightGBM access to genuine collaborative-filtering signal alongside
its existing popularity/activity features.

---

## Finding 21: Row-by-row df.apply() for ALS feature made training 187x slower -- fixed via vectorization

**Date found:** Immediately after adding the als_score fix from
Finding 20 -- fit time on the 1% sanity sample jumped to 1076.74s
(nearly 18 minutes), from ~6s before the feature was added.

**Root cause:** _als_score() was called via df.apply(..., axis=1) --
once per training row (299,260 individual Python-level calls), each
doing a dict lookup and a small numpy dot product separately. This
defeats numpy''s vectorization entirely and adds massive per-call
Python overhead -- textbook anti-pattern, confirmed by direct timing
rather than assumed from "it looks slow."

**Fix applied:** Replaced with _als_scores_batch(): one vectorized
pandas .map() for user/item index lookups across the whole dataframe,
one batched numpy fancy-indexing gather of the relevant embedding
rows, and one np.einsum("ij,ij->i", ...) call computing all row-wise
dot products in a single vectorized operation.

**Result:** Fit time dropped from 1076.74s to 5.74s on the identical
1% sample -- a ~187x speedup. Feature importance for als_score was
confirmed unchanged (1967 in both runs), proving the vectorized
version computes the mathematically identical result, just far faster.

**Broader lesson:** Confirms the standing project rule (see Finding 19
performance issue) that ANY per-row Python loop over a pandas
DataFrame for a computation that could be vectorized is a near-
certain future bottleneck once real data volume is reached -- the 1%
sanity test is for CORRECTNESS, but timing must also be checked before
trusting a fix will scale, not just "it eventually finished."

---

## Finding 23: Two-Tower scored 0.0 Recall@10 -- two distinct, evidence-confirmed root causes

**Date found:** Full model comparison -- Two-Tower scored 0.0 across
recall@10/ndcg@10/map@10, worse than the Popularity floor, despite
training loss decreasing normally across all 5 epochs (0.517 -> 0.475).

**Investigation, step by step:**
1. Ruled out embedding collapse: checked raw score distribution across
   all items for one user -- std=0.271, full range -1 to +0.99. Items
   ARE being meaningfully differentiated, not a degenerate model.
2. Confirmed the model DOES learn real personalization: checked the
   rank of a user''s own TRAINING-period liked item -- ranked 913 out
   of 115,983 items (top 0.79%), far better than random (~50,000
   expected). The architecture and training loop work correctly.
3. Root cause 1 -- cold-start items: 49.30% of all TEST-period
   relevant items across 2000 eval users never appeared anywhere in
   the training data. The model has literally no learned embedding for
   these items and can never recommend them, regardless of training
   quality. This affects roughly half of all possible correct answers.
4. Root cause 2 -- generalization gap: for a relevant TEST-period item
   that WAS known to training, checked its rank for the correct user
   -- 47,816 / 115,983 (top 41.2%), essentially indistinguishable from
   random chance. Contrast directly with finding #2 above (a training-
   period item ranked top 0.79% for the same kind of check). The model
   memorizes training-period preferences well but does not generalize
   to predict a user''s FUTURE preferences from past behavior -- textbook
   overfitting to the exact training interactions rather than learning
   transferable taste representations.

**Why both together fully explain the 0.0 score:** ~49% of correct
answers are structurally impossible (cold-start), and the model
performs near-randomly on the remaining ~51% it could theoretically
get right (generalization gap) -- multiplying roughly 0.51 x
(near-random chance of a top-10/20 hit out of 116K items) correctly
predicts an outcome indistinguishable from zero at this sample size.

**Not fixed further (documented as real limitation, not hidden):**
Two-Tower models are known in the literature to need substantially
more data and/or regularization (dropout, weight decay, more negative
samples, longer training) than classical methods to generalize well --
consistent with what was observed here. Proper fixing was out of scope
given time constraints; documented honestly rather than silently
tuned until a better number appeared, which would misrepresent what
was actually learned/verified.

---

## Finding 24: passlib incompatible with bcrypt >=4.1 -- known upstream issue, fixed via pinning

**Date found:** First auth module sanity test.

**What happened:** hash_password() raised AttributeError (module
bcrypt has no attribute __about__), followed by a confusing ValueError
about password length -- neither error came from our actual test
password (well under any length limit).

**Diagnosis:** Searched and confirmed this is a known, widely-reported
upstream compatibility break: passlib 1.7.4''s bcrypt backend detection
code reads bcrypt.__about__.__version__, which bcrypt removed starting
in version 4.1.0. Multiple independent GitHub issues (pyca/bcrypt#684,
#792; NixOS/nixpkgs#330315) confirm the same exact traceback across
unrelated projects -- not specific to our code. The second, more
confusing ValueError was passlib''s own internal self-test hash
(unrelated to our real password) failing as a side effect of the same
broken version-detection path.

**Fix applied:** Pinned bcrypt==4.0.1 explicitly in
requirements-backend.txt (the last version before the breaking
change), rather than waiting on an upstream passlib fix. Verified with
a full round-trip test: hash creation, correct-password verification,
wrong-password rejection, JWT token creation/decoding, and invalid-
token rejection all passed.

**Why it matters:** A good example of correctly distinguishing "our
code has a bug" from "two well-maintained libraries have a real
version-compatibility gap" -- confirmed via external search rather
than guessing at a code-level fix for what was actually a dependency
pinning issue.

---

## Finding 25: Cold-start users hit a documented dead end -- fixed with a real fallback, not a workaround

**Date found:** First live API test of /recommendations with a
genuinely new signup.

**What happened:** New user (just signed up, one rating submitted)
got a 404 from /recommendations. This was not a bug -- it is the
direct, expected consequence of Finding 23: the production ALS model
was trained on the historical Amazon Reviews dataset''s user IDs, and
a brand-new app_users.id has no corresponding ALS embedding.

**Fix applied:** Trained and saved a separate popularity-based
fallback list (models/popularity_fallback.json, top 100 items by a
Bayesian-adjusted popularity score, same formula as the Popularity
baseline model). /recommendations now falls back to this list when
ALS returns no recommendations, and the response includes an explicit
used_cold_start_fallback flag so the client (and any evaluator) can
distinguish a genuinely personalized recommendation from a fallback
one -- not hidden or presented as equivalent.

**Why this matters:** This is the standard, honest way production
recommenders handle new users (cold start) -- popularity/trending
fallback until enough interaction data accumulates for real
personalization. Documenting the flag in the API response itself
(rather than silently returning fallback recs indistinguishable from
real ones) keeps the system''s behavior auditable, consistent with the
project''s standing "explain the real behavior, do not hide it" principle.

---

## Finding 28: Popularity fallback list selected items with no title -- fixed by filtering on real metadata

**Date found:** After adding a title-lookup function to the API,
tested recommendations for a cold-start user -- recommended_titles
came back identical to recommended_parent_asins (raw ASINs, not real
titles).

**Diagnosis:** Directly queried dim_movie for the specific fallback
ASINs returned -- confirmed all of them had genuinely NULL titles in
the real data. This was not a bug in the title-lookup function itself
(which correctly falls back to the ASIN when no title exists) -- it
was a data-quality gap in HOW the fallback list itself was built:
train_popularity_fallback.py selected purely by rating volume/score,
with no check for whether the item had usable display metadata.

**Fix applied:** Added a filter requiring parent_asin to exist in
dim_movie with a non-null, non-empty title BEFORE ranking by
popularity score. Verified: 434,222 items in the full catalog have
real titles; the retrained top-100 fallback list now returns titles
like "Masterpiece: Downton Abbey Season 6" and "Shaun the Sheep"
instead of raw ASINs.

**Why it matters:** A good example of a metric being mathematically
correct (these genuinely were among the most popular items by rating
volume) while being practically useless for the actual product
surface (a UI needs a displayable title, not just a valid statistic).
Popularity/ranking logic and DISPLAY-readiness are two separate
constraints that both need to be satisfied, not just the one being
directly optimized.

---

## Finding 29: PowerShell Get-Content without -Encoding UTF8 corrupts non-ASCII characters -- broader risk than the BOM issue (Finding 12)

**Date found:** Star rating icons rendering as garbled text
(Ã¢Ëœâ€¦ visually) on the live Browse page after an edit via the
standard $content = Get-Content ... -Raw; $content.Replace(...);
WriteAllText(...) pattern used throughout this project.

**Diagnosis:** Read the raw file bytes directly in Python. Found the
star character (correct UTF-8: E2 98 85) had been corrupted into
C3 A2 CB 9C E2 80 A6 -- a double-encoding signature consistent with
Windows PowerShell 5.1''s Get-Content defaulting to the system codepage
(not UTF-8) when no -Encoding parameter is given, corrupting any
non-ASCII character the moment a file is read through it, then
re-writing the corrupted version via WriteAllText.

**Distinct from Finding 12:** Finding 12 was about Set-Content adding
an unwanted BOM. This is a DIFFERENT failure mode -- silent character
corruption during READ, not just an extra invisible byte on WRITE. Both
stem from the same root cause (PowerShell 5.1''s inconsistent default
encoding handling) but require different awareness: BOM breaks strict
parsers (Postgres SQL) immediately and loudly; this corruption is
silent until a human actually LOOKS at the rendered non-ASCII output --
it does not break code execution, so it can persist undetected for a
long time in files that are only ever read back programmatically.

**Fix applied (this instance):** Rewrote the corrupted byte sequence
directly in Python (reading/writing raw bytes), bypassing PowerShell''s
Get-Content/.Replace() pipeline entirely for this fix.

**Standing risk going forward:** Any file edited via the
Get-Content -Raw / .Replace() / WriteAllText pattern used throughout
this project is at risk if it contains non-ASCII characters (emoji,
curly quotes, special symbols, accented characters). Going forward,
either (a) avoid non-ASCII characters in generated code entirely where
possible, or (b) verify any file containing them via a direct byte-level
Python check after editing, rather than trusting Get-Content''s display
output, which itself can silently mask the corruption in the terminal.

---

## Finding 30: Fixed 6-item Browse list left users with nothing to rate -- fixed with real search + larger catalog

**Date found:** Direct user feedback while testing the live frontend --
a brand-new user who has not seen/used any of the 6 hardcoded seed
items has no way to interact with the app at all, making the whole
recommendation flow inaccessible to them.

**Why this matters:** A real, legitimate product gap, not a cosmetic
issue -- the entire personalization loop (rate items -> get
recommendations) depends on the user being ABLE to rate something
first. A 6-item fixed list is not a realistic browsing experience for
any real product.

**Fix applied:** Added two new endpoints -- GET /items/search (title
substring search via ILIKE against dim_movie) and GET /items/popular
(a real, large, popularity-ranked, titled catalog) -- replacing the
hardcoded 6-ASIN list. Both reuse the real title/genre-quality filters
already established in Finding 28 (must have a non-null title).

**Process note:** Hit a PowerShell string-escaping bug while writing
the SQL (an empty-string literal '''''''' inside a single-quoted
PowerShell string broke the parser and hung the terminal) -- resolved
by simplifying the SQL to rely on title IS NOT NULL + num_genres > 0
rather than needing an explicit empty-string comparison, avoiding the
fragile escaping entirely rather than fighting PowerShell''s quoting
rules.

---

## Finding 31: Closed the retrain-serve loop -- live app ratings now genuinely influence recommendations

**Date found:** After confirming a real app user permanently received
only the popularity fallback regardless of how many real ratings they
submitted (Finding 23/25''s cold-start limitation, previously just
documented and accepted).

**What was built:**
1. src/models/retrain_als.py -- pulls live app_ratings from Postgres,
   merges with the historical 7.4M-row dataset (no user_id collision
   risk: app user IDs are integers, historical are alphanumeric
   strings), retrains ALS on the combined set, saves the new model.
2. POST /admin/reload-model -- hot-reloads the retrained model into
   the running FastAPI process from disk, without a server restart.
   In a real production system this would be triggered automatically
   by a scheduled Airflow task, not called manually.

**Verified with real before/after evidence, not assumed:**
- Before retraining: GET /recommendations for a real app account
  (2 users, 37 real ratings total) returned used_cold_start_fallback:
  true -- the account was stuck on the generic popularity list despite
  genuine rating activity.
- Retrained ALS on 7,441,166 combined ratings (7,441,129 historical +
  37 live app ratings) in 21 seconds.
- After calling /admin/reload-model and re-querying the SAME account:
  used_cold_start_fallback: false, with genuinely different,
  personalized recommendations (e.g. "A Walk In The Woods" now
  appearing, not present in the earlier fallback list).

**Why this matters:** This is the difference between "trained a model
once and serve it forever" and a genuine, demonstrable MLOps loop --
user activity -> persisted data -> retraining pipeline -> updated
model -> updated serving, with real before/after proof at every step.
The infrastructure already built earlier (Airflow DAG orchestrating
load -> dbt -> the pipeline shape) is directly extensible to schedule
this retraining step automatically rather than the current manual
trigger -- documented as the natural next step for a true production
deployment, not built further here given project scope.

---

## Finding 32: Automated retraining DAG -- 6 distinct issues resolved to close the loop for real

**Date found:** Building retrain_als_pipeline, an Airflow DAG to
automate what Finding 31 proved manually (retrain ALS on live app
ratings, hot-reload the serving model).

**Six distinct real issues hit and resolved in sequence, each with
direct evidence, not guessed:**

1. ModuleNotFoundError: joblib -- Airflow container never had ML
   packages installed (requirements-airflow.txt only had data-pipeline
   deps). Fixed by adding joblib/implicit/scipy to the Dockerfile.

2. ModuleNotFoundError: mlflow -- retrain_als.py imported ALSRecommender
   from train_and_compare.py, which imports mlflow at module level for
   experiment tracking retrain_als.py does not need. Fixed properly (not
   just adding mlflow to the container) by extracting ALSRecommender into
   its own lightweight als_model.py with only its genuine dependencies
   (pandas, scipy, implicit) -- avoids pulling mlflow''s heavy dependency
   tree into a context that never uses it.

3. ImportError: libgomp.so.1 -- implicit''s compiled Cython extensions
   need the GNU OpenMP runtime, an OS-level shared library, not a pip
   package. pip install implicit succeeded; importing it at runtime
   failed. Fixed with apt-get install libgomp1 as root, before the
   USER airflow switch (system packages need root privileges).

4. Two separate PowerShell escaping failures while editing the
   Dockerfile -- a blank-line mismatch caused .Replace() to silently
   do nothing (same failure mode risk noted since early in this
   project), then a double-backslash Dockerfile syntax error from
   miscounted escape levels across PowerShell + Python string literals.
   Resolved by writing a small standalone .py fix script that
   programmatically strips/re-adds exactly one trailing backslash,
   verified via repr() at the byte level, rather than hand-typing
   escaped strings across two layers of quoting.

5. FileNotFoundError: models/als_production.joblib -- the models/
   folder was never mounted into the Airflow container at all (only
   dags/src/data/amazon_recs_dbt were). This was not just "create the
   missing directory" -- the deeper issue was that even if created,
   a model saved inside the container''s own isolated filesystem would
   never reach the actual models/ folder the Windows-hosted uvicorn
   server reads from, silently breaking the whole retrain-reload loop
   without an obvious error. Fixed with a real volume mount
   (../models:/opt/airflow/models), confirmed by listing the mounted
   directory from inside the container and seeing the real Windows
   files.

6. Final end-to-end verification: airflow tasks test on BOTH tasks
   individually -- retrain_als genuinely retrained on 7,441,166 combined
   ratings (37 live app ratings correctly pulled from Postgres''
   container-internal connection) and saved successfully;
   reload_serving_model successfully curled host.docker.internal:8000
   (Docker''s special hostname for reaching the host machine from a
   container) and received {"model_loaded": true} from the real,
   Windows-hosted, live API server.

**Why this matters:** A genuinely complete, automated MLOps loop --
schedule="@hourly" means live user ratings now flow into a retrained,
reloaded model with zero manual steps, closing the honest limitation
documented in Finding 23/25/31. This is also one of the strongest
sequences in the whole project for demonstrating real infrastructure
debugging discipline -- six genuinely different root causes, each
diagnosed with direct evidence before attempting a fix, none of them
guessed.

---

## Finding 33: Personalized ALS recommendations showed raw ASINs -- fixed with an evidence-sized over-fetch filter

**Date found:** After closing the retrain loop (Finding 32), a real
personalized recommendation set showed a mix of real titles and raw
ASINs -- confirmed the underlying items genuinely had null titles
(same class as Finding 28), but this was the first time it surfaced
through ALS''s own ranked output rather than the pre-filtered
popularity fallback list.

**Why ALS surfaces this and the fallback list didn''t:** the fallback
list was deliberately pre-filtered to only contain titled items
(Finding 28). ALS scores the full ~198K-item catalog with no such
filter, so any of its top-ranked candidates can legitimately be
untitled items.

**First fix attempt -- 3x over-fetch:** requested k*3 candidates from
ALS, filtered to titled-only, returned first k. Result: a k=10 request
returned only 4 titled items -- the 3x margin was insufficient.

**Root cause, verified empirically:** checked the real 30 raw ALS
candidates for one actual account -- only 4/30 (13%) had titles, far
below the 58% catalog-wide title rate (Finding 4/7/28). A user''s
top-ranked candidates are not a random catalog sample, so the
aggregate title rate does not transfer to what a specific user
actually gets recommended.

**Fix applied:** increased the over-fetch multiplier to 10x (based on
the observed ~7.5x shortfall, rounded up for margin), capped at 500 to
bound the request size. Verified with the same real account: a k=10
request now returns exactly 10 titled real recommendations (A Walk In
The Woods, Take Me Home, The Tomorrow War, ... The Martian, Daddy''s
Home), zero ASINs.

**Why this matters:** A good example of NOT trusting an aggregate
statistic (58% catalog-wide title rate) to size a per-request
parameter without checking the real, local distribution for the
actual use case -- the two numbers differed by more than 4x.

---

## Finding 34: db_models.py hardcoded the Postgres password, silently ignoring RECS_DB_PASSWORD

**Date found:** GCP deployment -- init_db() ran with no output and no
error against Cloud SQL, when a real password mismatch should have
raised a clear authentication error.

**Root cause:** DATABASE_URL in db_models.py was built as
f"postgresql+psycopg2://recs_user:recs_password@{DB_HOST}:{DB_PORT}/amazon_recs"
-- the password "recs_password" was hardcoded directly into the
f-string, never read from RECS_DB_PASSWORD, unlike DB_HOST and DB_PORT
which correctly used os.environ.get(). This inconsistency existed
since the file was first written (for local Docker use, where the
password genuinely was "recs_password") and was never caught because
every previous environment (Windows local, inside the Airflow
container) happened to use that same password.

**Fix applied:** Added DB_PASSWORD = os.environ.get("RECS_DB_PASSWORD",
"recs_password"), consistent with the pattern already used correctly
in load_to_postgres.py. Verified: init_db() now succeeds against Cloud
SQL with the real, different cloud password.

**Why it matters:** A good example of an inconsistency between two
files that do similar things (both connect to the same database) but
were written far apart in time -- the correct env-var pattern existed
in one file and was simply not applied to the other. Reinforces the
value of a final cross-check across all DB-connecting modules before
trusting a new environment, rather than assuming consistency.

---

## Finding 35: gcloud builds submit --tag does not support -f, and silently respects .gitignore for uploads

**Date found:** Backend GCP deployment -- local docker push failed
repeatedly with a network "broken pipe"/"closed connection" error on
large layers, so switched to gcloud builds submit to build+push from
Google''s infrastructure instead.

**Issue 1:** gcloud builds submit --tag ... -f docker/Dockerfile.backend
failed with "unrecognized arguments: -f .". Confirmed via official
docs: --tag mode only runs a plain docker build -t $TAG . looking for
a file literally named Dockerfile in the current directory -- it does
not support a custom Dockerfile path. Fix: created cloudbuild.yaml
with an explicit docker build step (-t, -f, . as separate args),
submitted via --config=cloudbuild.yaml instead of --tag.

**Issue 2, more subtle:** the build then failed at COPY
models/als_production.joblib -- file not found in build context. The
uploaded source archive was only 115.4 MiB, suspiciously small given
the model file alone is 338MB. Root cause: gcloud builds submit
silently falls back to respecting .gitignore''s exclusion rules when no
.gcloudignore exists -- and .gitignore correctly excludes models/
(deliberately, to avoid committing large binaries to git). Cloud
Build applied that same exclusion to the deployment upload, which
needs the opposite behavior (the model file must be included to be
baked into the image).

**Fix applied:** Created a separate .gcloudignore file, explicitly
re-including the two specific model files needed
(!models/als_production.joblib, !models/popularity_fallback.json)
while still excluding genuinely unnecessary bulk (venv/, raw data,
node_modules). Verified: rebuild succeeded, upload size increased
appropriately, all 11 Dockerfile steps completed, image pushed with a
real digest, STATUS: SUCCESS.

**Why it matters:** .gitignore and .gcloudignore serve genuinely
different purposes (what NOT to version-control vs. what NOT to
deploy) and can legitimately need to diverge -- assuming they should
match is a real, easy-to-miss deployment gotcha.

---

## Finding 37: ANTHROPIC_API_KEY silently deployed empty due to PowerShell session-scoped env vars

**Date found:** Live frontend showed "Failed to load recommendations"
on the /recommendations/summary page specifically (the endpoint using
the LLM layer) -- other endpoints (auth, plain /recommendations)
worked correctly, isolating the problem to the Anthropic client.

**Diagnosis:** A direct PowerShell test against the live backend URL
confirmed a real 500 error (not a frontend/CORS issue). Pulled Cloud
Run logs and found the real traceback: anthropic.TypeError -- "Could
not resolve authentication method... Expected api_key... to be set."
Checked the actual deployed environment variables directly via
gcloud run services describe -- confirmed ANTHROPIC_API_KEY was
present as a variable NAME but had no value at all, unlike the other
three env vars which all showed real values.

**Root cause:** The original deploy command used
--set-env-vars="...,ANTHROPIC_API_KEY=$env:ANTHROPIC_API_KEY" --
$env:ANTHROPIC_API_KEY is a PowerShell environment variable scoped to
a single terminal SESSION. It had been set in an earlier terminal
window during local testing, but not in the window where the actual
gcloud run deploy command was run, given how many different terminal
windows were used throughout this project. The deploy command silently
substituted an empty string rather than erroring, and gcloud accepted
an env var with no value without complaint.

**Fix applied:** Explicitly set $env:ANTHROPIC_API_KEY in the SAME
terminal session immediately before running gcloud run services update
--update-env-vars, updating only that one variable on the already-
deployed service (no image rebuild needed). Verified via
gcloud run services describe that the value was genuinely present
this time, then confirmed with a real end-to-end request that the LLM
summary endpoint now returns actual Claude Haiku output.

**Why it matters:** A good example of a deployment silently accepting
bad/missing configuration rather than failing loudly at deploy time --
the deploy command itself reported success even though a required
secret was empty. Worth remembering: env-var-driven secrets sourced
from shell session state are fragile across multiple terminal windows,
and verifying the ACTUAL deployed configuration (not just trusting
deploy success) is the only reliable check.

---
