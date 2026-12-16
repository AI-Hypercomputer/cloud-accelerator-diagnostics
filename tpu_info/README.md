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

### CPU-Only & Disaggregated Workloads (Pathways / Remote Prometheus)

In disaggregated deployments (such as Pathways on GKE), Python workloads,
Orbax checkpointing, and PyGrain data loaders run on a CPU-only controller pod
exposing Prometheus metrics on port `9431`, while TPU devices run on separate
TPU worker pods. `tpu-info query` supports both sides across `table`, `json`,
and `csv`:

#### Querying on CPU-Only Controller Hosts

Host-backed Prometheus metric groups (`orbax`, `pygrain`) bypass local TPU chip
detection and defer `libtpu` compatibility checks:

```bash
$ tpu-info query -g orbax -g pygrain
$ tpu-info query --metric orbax_write_size,pygrain_data_sources_read_size --format json
```

When a query on a CPU-only host mixes host (`orbax`, `pygrain`) and hardware
(`runtime`, `execution`, `network`) metrics, `tpu-info` returns the available
host metrics and gracefully skips hardware metrics (`TPU Hardware Metrics
Skipped` panel in `table`, `"ERROR: No TPU chips found."` per key in `json`, or
a `WARNING:` line on `stderr` in `csv`).

#### Scraping Remote Prometheus Endpoints (`--prometheus-url`)

From a TPU worker pod or sidecar, pass `--prometheus-url` (or
`--prometheus_url`) on `tpu-info query` or set environment variables to scrape
a remote controller alongside local TPU hardware metrics:

```bash
$ tpu-info query -g runtime -g orbax -g pygrain --prometheus-url pathways-head:9431
$ tpu-info query -g orbax --prometheus-url http://10.92.1.11:9431/metrics
$ PROMETHEUS_HOST=pathways-head tpu-info query -g runtime -g orbax --format json
```

Target endpoints resolve in strict precedence order (first non-blank wins):

1. `--prometheus-url` / `--prometheus_url` CLI flag (on `tpu-info query`)
2. `TPU_INFO_PROMETHEUS_URL`
3. Service-specific host (`ORBAX_PROMETHEUS_HOST` or `PYGRAIN_PROMETHEUS_HOST`)
4. `PROMETHEUS_HOST`
5. Default `http://localhost:<port>/metrics` (`9431`, or
   `ORBAX_PROMETHEUS_PORT` / `PYGRAIN_PROMETHEUS_PORT` when schemeless)

Only `http` and `https` schemes are accepted (schemeless `host` or `host:port`
defaults to `http://` with `/metrics`), and embedded credentials
(`user:pass@host`) are rejected.

***

## Universal Machine Exports (`--format=table|json|csv`)

Every subcommand supports `--format {table,json,csv}`.

### Dashboard Exports (`tpu-info dashboard --format json|csv`)

```json
{
  "timestamp": "2026-09-08T17:56:34.123456+00:00",
  "tpu_info_version": "1.0.0",
  "libtpu_version": "0.0.44",
  "topology": "8xv6e",
  "devices": [
    {
      "device_id": 0,
      "device_path": "/dev/vfio/0",
      "memory_used_bytes": 17673790423,
      "memory_total_bytes": 33543694582,
      "duty_cycle_pct": 99.8,
      "hbm_bandwidth_util_pct": null,
      "process": {"pid": 866115, "name": "python"}
    }
  ]
}
```

```csv
timestamp,device_id,device_path,memory_used_bytes,memory_total_bytes,duty_cycle_pct,hbm_bandwidth_util_pct,pid,process_name
2026-09-08T17:56:34.123456+00:00,0,/dev/vfio/0,17673790423,33543694582,99.8,,866115,python
2026-09-08T17:56:34.123456+00:00,1,/dev/vfio/1,17663053004,33543694582,100.0,,866115,python
```

### Process Monitor & Topology Exports (`pmon` / `topo --format json|csv`)

```json
[{"device_id": 0, "device_path": "/dev/vfio/0", "pid": 866115, "process_name": "python", "memory_used_bytes": 17673790423}]
```

```csv
device_id,device_path,pid,process_name,memory_used_bytes
0,/dev/vfio/0,866115,python,17673790423
1,/dev/vfio/1,866115,python,17663053004
```

```json
[{"pci_addr_full": "0000:00:04.0", "pci_base_addr": "0000:00:04", "core_index": 0, "device_id": "0x006f", "vfio_path": "/dev/vfio/0"}]
```

```csv
pci_addr_full,pci_base_addr,core_index,device_id,vfio_path
0000:00:04.0,0000:00:04,0,0x006f,/dev/vfio/0
0000:00:05.0,0000:00:05,0,0x006f,/dev/vfio/1
```

### Metric Catalog & Query Exports (`tpu-info query --format json|csv`)

Export the metric catalog with `tpu-info query --list-metrics --format json|csv`
(JSON groups `{"execution": [{"name": "...", "description": "..."}], ...}` or
CSV `group,name,description`), or export targeted metric queries:

```json
{
  "timestamp": "2026-09-08T17:56:34.123456+00:00",
  "metrics": {
    "hbm_usage": [
      {"device_id": 0, "memory_usage": 17673790423, "total_memory": 33543694582, "duty_cycle_pct": 99.8}
    ]
  }
}
```

Single-metric CSV queries emit plain headers and rows; multi-metric CSV queries
separate sections with `# Table: <title>`:

```csv
# Table: TPU Duty Cycle
Core ID,Duty Cycle (%)
0,99.80%
1,100.00%

# Table: TPU HBM Usage
Device,HBM Usage (GiB)
0,16.46 GiB / 31.24 GiB
1,16.45 GiB / 31.24 GiB
```

> **Metric Serialization**: `query --format json` reflects domain provider
> structures (`memory_usage`, `total_memory`), whereas `dashboard` and `pmon`
> serialize standardized byte keys (`memory_used_bytes`, `memory_total_bytes`).

### Stdout Purity & Shell Automation

In `--format json` and `--format csv` modes, diagnostics, streaming notices,
and deprecation warnings write to `stderr`, keeping `stdout` parseable:

```bash
# Total allocated HBM bytes across all devices
$ tpu-info dashboard --format json | jq '[.devices[].memory_used_bytes] | add'

# Devices with duty cycle above 90%
$ tpu-info dashboard --format json | jq '.devices[] | select(.duty_cycle_pct > 90)'

# Active PIDs and process names from CSV
$ tpu-info pmon --format csv | awk -F',' 'NR > 1 && $3 != "" {print $3, $4}'
```

***

## Backwards Compatibility & Migration Guide

`tpu-info` v1.0 preserves full backwards compatibility with v0.x flags. Bare
`tpu-info` and streaming flags route silently to `dashboard`; legacy
operational flags route to their new subcommands with a `stderr` notice:

| Legacy Invocation (v0.x) | Translated v1.0 Command | Notice | Behavior |
| :--- | :--- | :--- | :--- |
| `tpu-info` | `tpu-info dashboard` | No | 3-zone ASCII dashboard |
| `tpu-info --streaming --rate 2` | `tpu-info dashboard --streaming --rate 2` | No | Live dashboard refresh |
| `tpu-info -p` / `--process` | `tpu-info pmon` | `stderr` | Process & memory monitor |
| `tpu-info --list-metrics` / `--list_metrics` | `tpu-info query --list-metrics` | `stderr` | Metric catalog tree |
| `tpu-info --metric duty_cycle_percent` | `tpu-info query --metric duty_cycle_percent` | `stderr` | Targeted metric query |
| `tpu-info -g runtime` / `--group runtime` | `tpu-info query -g runtime` | `stderr` | Domain group query |

Global options (`--format`, `-v`/`--version`) work before or after the
subcommand:

```bash
$ tpu-info --format json pmon
$ tpu-info pmon --format json
```

***

[^1]: Releases from before 2024 may not be compatible.
