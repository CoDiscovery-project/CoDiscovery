# CoDiscovery

**CoDiscovery**, a system that orchestrates LLM-based agent teams for collaborative data asset discovery.

It retrieves metric definitions and prior decisions, plans searches across BI, lineage and knowledge sources, and selects assets using field coverage, time grain and access permissions. The browser shows the evidence behind each selection alongside a retrieval-score baseline drawn from the same candidate pool.

## Interactive demo

Both walkthroughs run in your browser using the same synthetic Spring Sale data.

- [Spring Sale acquisition and retention](https://codiscovery-project.github.io/CoDiscovery/?view=classic&example=spring_sale_performance) — select **Run**, then **Submit workflow**. Follow the team as it traces campaign signups to user activity in the week after the sale.
- [Spring Sale acquisition lookup](https://codiscovery-project.github.io/CoDiscovery/?view=classic&example=spring_sale_acquisition_lookup) — select **Run** to see how a verified dashboard answers the acquisition question directly.

## Demo video

[Download the CoDiscovery walkthrough (MP4, 4:50, 68 MiB)](https://github.com/CoDiscovery-project/CoDiscovery/releases/download/demo-video/CoDiscovery.mp4). The video follows a question about spring sale retention through planning, retrieval, and asset selection.

## Run locally

Use Python 3.11. From the repository root, install the pinned runtime dependencies and start the application.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r deploy/requirements.lock
cd backend
../.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8080
```

Open the [local application](http://127.0.0.1:8080/), choose a question and select **Run**. When planning pauses, confirm the proposed workflow to continue. In the selection view, inspect the primary assets, alternatives and exclusions. Set the baseline's *K* to the number of primary assets to compare both methods at the same budget. The application uses local services and requires no API keys.

To run the same application with Docker, execute these commands from the repository root.

```sh
docker build -t codiscovery .
docker run --rm -p 127.0.0.1:8080:8080 codiscovery
```

## Reproduce an asset decision

| Question | Reference selection | Evidence to inspect |
| --- | --- | --- |
| Last 7 days DAU and CTR by platform | `app.user_active_d` for DAU and `app.ad_perf_board_d` for CTR | The top two by retrieval score include a monthly CTR table. Compare its grain with the requested daily breakdown. |
| Last 30 days CTR by platform | `app.ad_perf_board_d` | A rolling 30-day window requires finer time resolution than the top-ranked monthly table provides. |
| Last 7 days DAU and GMV by channel | `app.user_active_d` for DAU and `app.trade_overview_d` for GMV | The finance audit asset ranks highly for GMV. Its access requirement places it among the alternatives. |

The first question replays a saved five-stage trace when its inputs and workflow match the recording. Changing the token budget, concurrency limit or workflow can trigger recomputation. The other two questions run the local pipeline. The catalog, query history and example rows were created for the walkthroughs.

## Reproduce a cohort calculation

Open [the standalone cohort walkthrough](downloads/cohorts/index.html) from a local copy of the repository. Choose a case, run it and confirm the workflow. The browser calculates the result from the included rows.

| Case | Numerator | Denominator | Result |
| --- | ---: | ---: | ---: |
| Campaign retention on day seven | 2 retained users | 5 eligible users | 40.0% |
| Coupon-order refunds within seven days | 2 refunded orders | 6 eligible orders | 33.3% |

The [cohort records](examples/cohorts/examples.json) list the fields, observation windows, row identifiers and expected membership for each calculation. After editing them, rebuild the standalone page with `python3.11 examples/cohorts/build.py` from the repository root.

## Repository guide

| Location | Contents |
| --- | --- |
| [index.html](index.html) | Browser interface served by FastAPI |
| [backend/app/stages](backend/app/stages) | Knowledge retrieval, task interpretation, planning, candidate retrieval, selection and feedback |
| [backend/prompts](backend/prompts) | Role instructions and structured response contracts |
| [backend/app/services](backend/app/services) | Asset catalog and metric definitions |
| [backend/data](backend/data) | Six example entries used to initialize retrieval history |
| [backend/app/fixtures](backend/app/fixtures) | Saved DAU/CTR trace and daily platform counts |
| [backend/tests](backend/tests) | Checks for stage behavior, replay conditions, selection evidence and local execution |

## Run the tests

From the repository root, use the virtual environment created above.

```sh
.venv/bin/python -m pip install -r backend/requirements-dev.txt
cd backend
../.venv/bin/python -m pytest -q
```
