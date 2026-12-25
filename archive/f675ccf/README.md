# Source index for the pre-refactor interfaces

This directory preserves selected original files from [panasee/OmniFinan at f675ccf](https://github.com/panasee/OmniFinan/tree/f675ccff391df607db454cea90ddd9c4fe57c04e). The paths below are relative to [src/omnifinan](src/omnifinan/). The package build reads the repository's active `src/` tree only. This archive is for reuse and inspection. It has no standalone runtime, provider registration or callable entry point.

| Former entry or feature | Archived source |
| --- | --- |
| `run_hedge_fund`, workflow configuration | [core/workflow.py](src/omnifinan/core/workflow.py), [core/config.py](src/omnifinan/core/config.py) |
| Analyst graph, state, prompts, portfolio and risk logic | [agents/](src/omnifinan/agents/) |
| Model clients and providers | [llm/](src/omnifinan/llm/), [utils/](src/omnifinan/utils/) |
| CLI, REST and application startup | [main.py](src/omnifinan/main.py), [presentation/](src/omnifinan/presentation/) |
| AI backtester and report orchestration | [backtester.py](src/omnifinan/backtester.py), [research/report_pipeline.py](src/omnifinan/research/report_pipeline.py) |
| Former query builders and search connectors | [data/news.py](src/omnifinan/data/news.py) |
| Agent and portfolio model definitions | [data_models.py](src/omnifinan/data_models.py) |
| Graph export | [visualize.py](src/omnifinan/visualize.py) |

The first five rows cover 33 files moved out of the active package. The last three files are complete original versions of modules that still have active counterparts. Avoid copying them over the working files. The [retained API and service imports](../../src/omnifinan/docs/interface-reference.md#retained-legacy-integrations) are documented separately.

To inspect any other original file or test from a checkout with the original commit, run `git show f675ccff391df607db454cea90ddd9c4fe57c04e:src/omnifinan/unified_api.py` with the desired path. To reconstruct the original tracked source separately, use `git archive --format=zip --output=../omnifinan-original.zip f675ccff391df607db454cea90ddd9c4fe57c04e` from the repository root. Review dependencies and external service requirements before reactivating old features.
