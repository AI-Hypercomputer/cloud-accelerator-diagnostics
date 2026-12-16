<!--
 Copyright 2023 Google LLC
 
 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at
 
      https://www.apache.org/licenses/LICENSE-2.0
 
 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 -->
# Changelog

<!--
Changelog follows the https://keepachangelog.com/ standard.
-->

## [1.0.0] - Unreleased

### Added

* Unified 3-zone pure-ASCII TUI dashboard (`rich.box.ASCII`) combining header
  metadata, core device status bar gauges, and process ownership.
* Subparser CLI hierarchy with `dashboard`, `pmon`, `topo`, and `query`
  subcommands while retaining backwards-compatible routing for v0.x flags.
* Universal machine-readable exports (`--format=table|json|csv`) across all
  subcommands and `--version`, preserving clean `stdout` by routing warnings
  and status messages to `stderr`.
* Central `MetricRegistry` and domain providers organizing 57 metrics across
  5 groups (`execution`, `network`, `orbax`, `pygrain`, `runtime`), with tree
  discovery (`query --list-metrics`), multi-metric queries, `-g/--group`, and
  `-f/--filter`.
* Continuous streaming mode (`--streaming`, `--no-streaming`, `--rate`) for
  `dashboard` and `pmon` with an enforced 30 FPS (`0.033s`) safety cap.
* Disaggregated Pathways and CPU-only support: run `orbax`/`pygrain` queries on
  CPU-only controller hosts without local TPUs, scrape remote controllers via
  `--prometheus-url` or environment variable overrides, and batch-scrape
  Prometheus endpoints once per query.

### Changed

* Raised minimum supported Python version to `>=3.10` and modernized type
  annotations to PEP 585/604 syntax.
* Enriched `pyproject.toml` PyPI metadata (description, classifiers, keywords,
  and Documentation/Issues/Changelog project URLs).

### Fixed

* Rejected non-positive and non-finite (`NaN`, `inf`, `-inf`) streaming
  `--rate` values in `dashboard` and `pmon`.
* Switched `Compatibility Warning` and transfer-latency status/error panels to
  `rich.box.ASCII` for cross-terminal consistency.
* Preserved `# Table: <title>` section headers in multi-table CSV exports for
  `orbax` and `pygrain` queries.
* Excluded `*_test.py` unit test files from built wheel distributions.

## [0.14.2]

* Fixed fatal check failure when importing `tpu_info` directly.

## [0.14.1]

* Fixed `ZeroDivisionError` in HLO execution timing calculation when the TPU is
  idle.
* Fixed potential Rich markup rendering injection in telemetry and error text.

## [0.14.0]

* Added support for PyGrain and Orbax metrics from the local Prometheus server.
