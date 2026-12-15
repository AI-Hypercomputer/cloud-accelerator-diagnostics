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
# `tpu-info` CLI

`tpu-info` is a command-line tool and Python library for detecting Cloud TPU
accelerators, inspecting OS process ownership, auditing interconnect hardware
topologies, and querying real-time performance telemetry from `libtpu` and local
or remote Prometheus endpoints. See the
[Cloud TPU `tpu-info` documentation](https://cloud.google.com/tpu/docs/tpu-info-cli)
for additional Cloud TPU monitoring guides.

**Note**: Accessing `libtpu` runtime utilization metrics (HBM memory usage,
TensorCore duty cycle, buffer transfer latencies) requires an active workload on
the host using a supported ML framework such as JAX or PyTorch (TorchTPU /
PyTorch/XLA). Host-level Prometheus metrics (`orbax`, `pygrain`) can also be
queried on CPU-only controller nodes or scraped remotely (for example, in
disaggregated Pathways deployments). See [Usage](#usage) for details.

***

## What's New in Version 1.0.0

🚀 **New Features**

* **Unified ASCII TUI Dashboard**: 3-zone dashboard (Header, Core Device Status
  with ASCII bar gauges, Process Ownership) rendered with `rich.box.ASCII` for
  SSH, tmux, and serial consoles.
* **Subparser CLI Hierarchy**: Dedicated `dashboard`, `pmon`, `topo`, and
  `query` subcommands with universal `--format=table|json|csv` machine exports
  and clean `stdout` for pipelines.
* **Metric Taxonomy & Filtering**: 57 metrics across 5 domain groups
  (`execution`, `network`, `orbax`, `pygrain`, `runtime`), tree discovery
  (`query --list-metrics`), multi-metric queries, `-g/--group`, and
  `-f/--filter`.
* **Real-Time Streaming**: Continuous refresh (`--streaming`, `--no-streaming`,
  `--rate <seconds>`) for `dashboard` and `pmon` with a 30 FPS (`0.033s`) cap.
* **Backwards Compatibility**: Bare `tpu-info` routes to `dashboard`; legacy
  v0.x flags (`-p`/`--process`, `--list-metrics`, `--metric`, `-g`/`--group`)
  route transparently with `stderr` deprecation notices.
* **Modular Registry & Pathways Support**: Central `MetricRegistry` with
  single-scrape Prometheus batching, CPU-only `orbax`/`pygrain` queries, and
  `--prometheus-url` / env overrides for disaggregated Pathways workloads.

🛠️ **Compatibility & Bug Fixes**

* Requires **Python 3.10+** (PEP 585/604 type annotations) and rejects
  non-positive or non-finite (`NaN`, `inf`, `-inf`) streaming `--rate` values.
* Uses `rich.box.ASCII` for `Compatibility Warning` and latency warning/error
  panels, preserves `# Table: <title>` in multi-table CSV exports, and excludes
  `*_test.py` from built wheels. See
  [CHANGELOG](https://github.com/AI-Hypercomputer/cloud-accelerator-diagnostics/blob/main/tpu_info/CHANGELOG.md)
  for `0.14.x` history.

***

## Installation

```bash
pip install tpu-info

# Or install from source
pip install git+https://github.com/AI-Hypercomputer/cloud-accelerator-diagnostics/#subdirectory=tpu_info
```

### Python Environment Compatibility

`tpu-info` v1.0.0 requires **Python 3.10 or newer**:

- **Python 3.10 & 3.11**: Supported for all `libtpu` SDK telemetry metrics
  (`libtpu == 0.0.20` specifically requires Python 3.11).
- **Python 3.12+**: Supported with `libtpu > 0.0.20` (for example, `0.0.23+`).
  With `libtpu <= 0.0.20` or without `libtpu`, device detection, `topo`, and
  `pmon` remain available while `libtpu` SDK metrics show a warning panel.

***

## Version & Compatibility Checking

Check installed versions with `--version` (or `-v`):

```bash
$ tpu-info --version
- tpu-info version: 1.0.0
- libtpu version: 0.0.44
- accelerator type: v6e
```

In an incompatible environment (for example, without `libtpu`), `tpu-info`
displays an ASCII warning panel and reports `N/A`:

```text
$ tpu-info --version
ERROR: libtpu not found.
+--------------------------- Compatibility Warning ----------------------------+
| Some features are disabled due to an incompatibility between the libtpu SDK  |
| (version missing) and Python 3.12.                                           |
|                                                                              |
| For full functionality, please use a different Python environment.           |
+------------------------------------------------------------------------------+
- tpu-info version: 1.0.0
- libtpu version: N/A (incompatible environment)
- accelerator type: N/A (incompatible environment)
```

Machine-readable version output (`--format json` or `--format csv`):

```json
{
  "tpu_info_version": "1.0.0",
  "libtpu_version": "0.0.44",
  "accelerator_type": "v6e"
}
```

```csv
tpu_info_version,libtpu_version,accelerator_type
1.0.0,0.0.44,v6e
```

***

## Usage

Start a TPU workload with a supported ML framework[^1] such as JAX or PyTorch
(TorchTPU / PyTorch/XLA), then run `tpu-info` on the host:

```python
# JAX
import jax
print("Available TPU devices:", jax.device_count())
tensor = jax.numpy.ones((1000, 1000))

# PyTorch (TorchTPU / PyTorch/XLA)
import torch
import torch_xla
tensor = torch.randn((1000, 1000), device=torch_xla.device())
```

***

## Unified TUI Dashboard (`tpu-info` / `tpu-info dashboard`)

Displays Zone 1 (Header), Zone 2 (Core Device Status with ASCII bar gauges),
and Zone 3 (Process Ownership; abbreviated to 2 of 8 devices):

```text
$ tpu-info
+------------------------------------------------------------------------------+
| tpu-info Version: 1.0.0               |   Timestamp: 2026-09-08 17:56:34 UTC |
| libtpu Version:   0.0.44              |   Mode: One-shot                     |
| TPU Topology:     8xv6e               |                                      |
+------------------------------------------------------------------------------+
TPU Device Status
+------------------------------------------------------------------------------+
|           | Memory Usage   | Memory Bar     | HBM Bandwidth  | TensorCore    |
| Device ID | (Used/Total)   | Gauge          | Util           | Duty Cycle    |
|-----------+----------------+----------------+----------------+---------------|
| 0         | 16.46 GiB /    | [|||||.....]   | [..........]   | [||||||||||]  |
|           | 31.24 GiB      | 52.7%          | N/A            | 99.8%         |
| 1         | 16.45 GiB /    | [|||||.....]   | [..........]   | [||||||||||]  |
|           | 31.24 GiB      | 52.7%          | N/A            | 100.0%        |
| ...       | ...            | ...            | ...            | ...           |
+------------------------------------------------------------------------------+
TPU Process Monitor
+------------------------------------------------------------------------------+
|           | Device Path / VFIO   |        |              |                   |
| Device ID | Path                 | PID    | Process Name | Memory Allocation |
|-----------+----------------------+--------+--------------+-------------------|
| 0         | /dev/vfio/0          | 866115 | python       | 16.46 GiB         |
| 1         | /dev/vfio/1          | 866115 | python       | 16.45 GiB         |
| ...       | ...                  | ...    | ...          | ...               |
+------------------------------------------------------------------------------+
```

> **Telemetry Resilience**: When no workload is running or RPCs are unreachable,
> `tpu-info` shows a `Telemetry Warning` panel and renders `N/A` gauges.

### Continuous Streaming Mode

Refresh continuously with `--streaming` and a positive, finite `--rate <sec>`
(default `1.0`s, capped at 30 FPS / `0.033`s); pass `--no-streaming` to disable:

```bash
tpu-info dashboard --streaming --rate 2
```

Streaming also works with `--format json` and `--format csv`, emitting
snapshots to `stdout` and status notices to `stderr`.

***

## Dedicated Process Monitor (`tpu-info pmon`)

Isolate per-chip PIDs and memory allocations (supports `--streaming`,
`--no-streaming`, `--rate`, and `--format {table,json,csv}`):

```text
$ tpu-info pmon
TPU Process Monitor
+------------------------------------------------------------------------------+
|           | Device Path / VFIO   |        |              |                   |
| Device ID | Path                 | PID    | Process Name | Memory Allocation |
|-----------+----------------------+--------+--------------+-------------------|
| 0         | /dev/vfio/0          | 866115 | python       | 16.46 GiB         |
| 1         | /dev/vfio/1          | 866115 | python       | 16.45 GiB         |
| ...       | ...                  | ...    | ...          | ...               |
+------------------------------------------------------------------------------+
```

***

## Hardware Interconnect Topology (`tpu-info topo`)

Display physical PCI bus addresses, core indices, device IDs, and VFIO paths:

```text
$ tpu-info topo
TPU Topology & PCI/IOMMU Mappings
+------------------------------------------------------------------------------+
| PCI Address     | PCI Base        |            |           | VFIO Path       |
| (Full)          | Address         | Core Index | Device ID | (IOMMU)         |
|-----------------+-----------------+------------+-----------+-----------------|
| 0000:00:04.0    | 0000:00:04      | 0          | 0x006f    | /dev/vfio/0     |
| 0000:00:05.0    | 0000:00:05      | 0          | 0x006f    | /dev/vfio/1     |
| ...             | ...             | ...        | ...       | ...             |
+------------------------------------------------------------------------------+
```

***

## Targeted Metric Querying (`tpu-info query`)

### Metric Catalog Discovery (`--list-metrics`)

List all 57 registered metrics grouped across 5 domain namespaces:

```text
$ tpu-info query --list-metrics
Supported Telemetry Metrics
├── execution (6 metrics)
│   ├── core_state: TPUz core states (Chip ID, Global Core ID, Core Type, xdb Server)
│   ├── hlo_exec_timing: HLO execution timing distribution in microseconds
│   └── ... (hlo_queue_size, queued_programs, sequencer_state, sequencer_state_detailed)
├── network (8 metrics)
│   ├── buffer_transfer_latency: Cumulative distribution of DCN transfer latencies in microseconds
│   ├── collective_e2e_latency: Cumulative distribution of collective end-to-end latencies in microseconds
│   └── ... (device_to_host/host_to_device, grpc_tcp_*, host_compute, inbound_buffer)
├── orbax (33 metrics)
│   ├── checkpoint_write_async_blocking_duration: ... (/jax/checkpoint/write/async/blocking_duration_secs)
│   └── ... (32 additional Orbax read/write checkpoint metrics)
├── pygrain (5 metrics)
│   ├── pygrain_data_sources_read_size: Pygrain Data Sources Read Size (/grain/python/data_sources/bytes_read)
│   └── ... (4 additional PyGrain dataloader/dataset metrics)
└── runtime (5 metrics)
    ├── duty_cycle_percent: TPU TensorCore duty cycle percentage per core
    ├── hbm_usage: TPU HBM memory usage per device (GiB)
    └── ... (runtime_hbm_utilization, tensorcore_idle_duration, tensorcore_utilization)
```

### Multi-Metric Extraction & Domain Groups (`-g`, `--group`)

Query multiple metrics (comma-separated, space-separated, or repeated
`--metric` flags) or entire domain groups (`-g`/`--group`):

```bash
$ tpu-info query --metric duty_cycle_percent,hbm_usage
$ tpu-info query -g runtime -g network
```

```text
TPU Duty Cycle
+--------------------------+
| Core ID | Duty Cycle (%) |
|---------+----------------|
| 0       | 99.80%         |
| 1       | 100.00%        |
| ...     | ...            |
+--------------------------+
TPU HBM Usage
+--------------------------------+
| Device | HBM Usage (GiB)       |
|--------+-----------------------|
| 0      | 16.46 GiB / 31.24 GiB |
| 1      | 16.45 GiB / 31.24 GiB |
| ...    | ...                   |
+--------------------------------+
```

> **Domain Prerequisites**: `orbax` requires
> `ENABLE_ORBAX_PROMETHEUS_TELEMETRY=true` and `pygrain` requires
> `ENABLE_PYGRAIN_PROMETHEUS_TELEMETRY=true` (default
> `http://localhost:9431/metrics`; override via `--prometheus-url` or
> `TPU_INFO_PROMETHEUS_URL` / `*_PROMETHEUS_HOST` / `*_PROMETHEUS_PORT`).
> `network` multi-slice latency metrics require
> `TPU_RUNTIME_METRICS_PORTS=8431,8432,8433,8434`.

### Key-Value Metric Filtering (`-f`, `--filter`)

Attach at most one `-f`/`--filter` to the preceding metric. The `percentile`
filter (`p50`, `p90`, `p95`, `p999`) is supported for the six transfer and
host-compute latency metrics (`buffer_transfer_latency`,
`inbound_buffer_transfer_latency`, `host_to_device_transfer_latency`,
`device_to_host_transfer_latency`, `collective_e2e_latency`,
`host_compute_latency`):

```bash
$ tpu-info query --metric buffer_transfer_latency -f "percentile:[p50,p90]"
```

***

[^1]: Releases from before 2024 may not be compatible.
