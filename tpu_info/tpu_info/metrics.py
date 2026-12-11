# Copyright 2023 Google LLC
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
#      https://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Client library for libtpu runtime metrics."""
import dataclasses
import enum
import ipaddress
import itertools
import os
import typing
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from tpu_info import device
import grpc
from immutabledict import immutabledict
from prometheus_client.core import Metric
from prometheus_client.parser import text_string_to_metric_families

from tpu_info.proto import tpu_metric_service_pb2 as tpu_metrics
from tpu_info.proto import tpu_metric_service_pb2_grpc as tpu_metrics_grpc
from tpu_info.proto import tpu_telemetry_pb2


@dataclasses.dataclass
class QueuedProgram:
  """Structured data for a program queued for execution."""

  run_id: int
  launch_id: int
  program_fingerprint: str


@dataclasses.dataclass
class SequencerState:
  """Structured data for the state of a sequencer of a single TPU core."""

  sequencer_type: str
  sequencer_index: int
  pc: int
  tag: int
  tracemark: int
  program_id: int
  run_id: int
  hlo_location: str | None = None
  hlo_detailed_info: str | None = None


@dataclasses.dataclass
class CoreState:
  """Structured data for the state of a single TPU core."""

  global_core_id: int
  chip_id: int
  core_on_chip_index: int
  core_type: str
  xdb_server: bool
  sequencer_states: list[SequencerState]
  program_fingerprint: str
  error_message: str | None = None
  queued_programs: list[QueuedProgram] = dataclasses.field(default_factory=list)


class MetricName(enum.Enum):
  """Metric names defined in libtpu."""

  TOTAL_MEMORY = "tpu.runtime.hbm.memory.total.bytes"
  MEMORY_USAGE = "tpu.runtime.hbm.memory.usage.bytes"
  DUTY_CYCLE_PCT = "tpu.runtime.tensorcore.dutycycle.percent"
  BUFFER_TRANSFER_LATENCY_US = (
      "megascale.dcn_transfer_latencies.microsecond.cumulative.distribution"
  )
  INBOUND_BUFFER_TRANSFER_LATENCY_US = "megascale.dcn_inbound_transfer_latencies.microsecond.cumulative.distribution"
  HOST_TO_DEVICE_TRANSFER_LATENCY_US = "megascale.host_to_device_transfer_latencies.microsecond.cumulative.distribution"
  DEVICE_TO_HOST_TRANSFER_LATENCY_US = "megascale.device_to_host_transfer_latencies.microsecond.cumulative.distribution"
  COLLECTIVE_E2E_LATENCY_US = "megascale.collective_end_to_end_latencies.microsecond.cumulative.distribution"
  HOST_COMPUTE_LATENCY_US = "megascale.mxla_compute_latencies.microsecond.cumulative.distribution"
  GRPC_TCP_MIN_RTT_US = "megascale.grpc_tcp_min_rtt.microsecond.cumulative.distribution"
  GRPC_TCP_DELIVERY_RATE_MBPS = "megascale.grpc_tcp_delivery_rate.Mbps.cumulative.distribution"
  HBM_BW_UTIL = "tpu.runtime.hbm.utilization.percent"
  TENSORCORE_IDLE_DURATION = "tpu.runtime.tensorcore.idle_duration.seconds"
  HLO_QUEUE_SIZE = "hlo.queue.size.gauge"
  HLO_EXECUTION_TIMING_DISTRIBUTION_MICROSECONDS = (
      "hlo.execution.timing.distribution.microseconds"
  )


class Usage(typing.NamedTuple):
  """Usage measurements for a TPU device."""

  device_id: int
  memory_usage: int
  total_memory: int
  duty_cycle_pct: float


class HloQueueSize(typing.NamedTuple):
  """HLO queue size measurements for a TPU device."""

  device_id: int
  queue_size: int


class HloExecutionTiming(typing.NamedTuple):
  """HLO execution timing measurements for a TPU device."""

  device_id: int
  mean: float
  p50: float
  p90: float
  p95: float
  p999: float


class TransferLatencyDistribution(typing.NamedTuple):
  """Distribution measurements."""

  transfer_size: str
  p50: float
  p90: float
  p95: float
  p999: float



LIBTPU_METRIC_MAP = {
    "buffer_transfer_latency": MetricName.BUFFER_TRANSFER_LATENCY_US.value,
    "inbound_buffer_transfer_latency": (
        MetricName.INBOUND_BUFFER_TRANSFER_LATENCY_US.value
    ),
    "host_to_device_transfer_latency": (
        MetricName.HOST_TO_DEVICE_TRANSFER_LATENCY_US.value
    ),
    "device_to_host_transfer_latency": (
        MetricName.DEVICE_TO_HOST_TRANSFER_LATENCY_US.value
    ),
    "collective_e2e_latency": MetricName.COLLECTIVE_E2E_LATENCY_US.value,
    "host_compute_latency": MetricName.HOST_COMPUTE_LATENCY_US.value,
    "grpc_tcp_min_rtt": MetricName.GRPC_TCP_MIN_RTT_US.value,
    "grpc_tcp_delivery_rate": MetricName.GRPC_TCP_DELIVERY_RATE_MBPS.value,
    "runtime_hbm_utilization": MetricName.HBM_BW_UTIL.value,
    "tensorcore_idle_duration": MetricName.TENSORCORE_IDLE_DURATION.value,
    "hlo_queue_size": MetricName.HLO_QUEUE_SIZE.value,
    "hlo_exec_timing": (
        MetricName.HLO_EXECUTION_TIMING_DISTRIBUTION_MICROSECONDS.value
    ),
}


class PrometheusConnectionError(Exception):
  """Connection to Prometheus server failed."""

  pass


PROMETHEUS_DEFAULT_HOST = "localhost"
_ALLOWED_PROMETHEUS_SCHEMES = frozenset({"http", "https"})


def _strip_url_userinfo(url: str) -> str:
  """Removes any embedded userinfo (username/password) from a URL."""
  parts = urllib.parse.urlsplit(url)
  if "@" not in parts.netloc:
    return url
  _, hostport = parts.netloc.rsplit("@", 1)
  return urllib.parse.urlunsplit(
      (parts.scheme, hostport, parts.path, parts.query, parts.fragment)
  )


def format_prometheus_url(
    port: int = 9431,
    host: str | None = None,
    url: str | None = None,
) -> str:
  """Formats and validates the Prometheus metrics scrape URL.

  Args:
    port: Default or configured port number (default: 9431).
    host: Optional host or host:port override.
    url: Optional explicit URL or host[:port] override (highest precedence).

  Returns:
    The full HTTP/HTTPS URL to the Prometheus `/metrics` endpoint.

  Raises:
    ValueError: If the target uses an unsupported scheme, embeds
      userinfo/credentials, contains whitespace, lacks a hostname, or has an
      invalid port.
  """
  candidates = (
      url,
      os.environ.get("TPU_INFO_PROMETHEUS_URL"),
      host,
      os.environ.get("PROMETHEUS_HOST"),
  )
  target = next((c.strip() for c in candidates if c and c.strip()), "")
  if not target:
    return f"http://{PROMETHEUS_DEFAULT_HOST}:{port}/metrics"
  if any(ch.isspace() for ch in target):
    raise ValueError("Prometheus URL must not contain whitespace.")

  scheme_sep = target.find("://")
  has_scheme = scheme_sep != -1 and not any(
      sep in target[:scheme_sep] for sep in ("/", "?", "#")
  )
  if has_scheme:
    parts = urllib.parse.urlsplit(target)
    if parts.scheme not in _ALLOWED_PROMETHEUS_SCHEMES:
      raise ValueError(
          f"Unsupported Prometheus URL scheme: {parts.scheme!r}."
          " Expected 'http' or 'https'."
      )
  else:
    sep_idx = min(
        (
            idx
            for idx in (target.find("/"), target.find("?"), target.find("#"))
            if idx != -1
        ),
        default=len(target),
    )
    authority, tail = target[:sep_idx], target[sep_idx:]
    try:
      addr = ipaddress.ip_address(authority)
    except ValueError:
      addr = None
    if isinstance(addr, ipaddress.IPv6Address):
      target = f"[{authority}]{tail}"
    parts = urllib.parse.urlsplit(f"http://{target}")

  if "@" in parts.netloc:
    raise ValueError("Prometheus URL must not contain userinfo/credentials.")

  hostname = parts.hostname
  if not hostname:
    raise ValueError("Prometheus URL must include a hostname.")
  if parts.netloc.endswith(":"):
    raise ValueError("Prometheus URL contains an empty port.")

  parsed_port = parts.port  # Raises ValueError on invalid or out-of-range port.
  if parsed_port == 0:
    raise ValueError("Prometheus URL port must be between 1 and 65535.")

  effective_port = (
      parsed_port if parsed_port is not None else (None if has_scheme else port)
  )
  host_part = f"[{hostname}]" if ":" in hostname else hostname
  netloc = (
      f"{host_part}:{effective_port}"
      if effective_port is not None
      else host_part
  )

  if not parts.path:
    path = "/metrics"
  elif parts.path.endswith("/"):
    path = f"{parts.path}metrics"
  else:
    path = parts.path

  return urllib.parse.urlunsplit(
      (parts.scheme, netloc, path, parts.query, parts.fragment)
  )


def format_prometheus_target_desc(
    port: int = 9431,
    host: str | None = None,
    url: str | None = None,
    *,
    target_url: str | None = None,
) -> str:
  """Returns a human-readable scrape target description for error messages."""
  resolved_url = (
      _strip_url_userinfo(target_url)
      if target_url is not None
      else format_prometheus_url(port, host=host, url=url)
  )
  default_url = f"http://{PROMETHEUS_DEFAULT_HOST}:{port}/metrics"
  return (
      f"at {resolved_url}" if resolved_url != default_url else f"on port {port}"
  )


def scrape_prometheus(
    port: int,
    host: str | None = None,
    url: str | None = None,
) -> list[Metric]:
  """Scrapes Prometheus metrics from the given port, host, or URL.

  Args:
    port: The port number to scrape metrics from.
    host: Optional hostname or host:port to scrape metrics from.
    url: Optional full URL or host[:port] override to scrape metrics from.

  Returns:
    A list of Metric objects.

  Raises:
    ValueError: If the configured Prometheus URL or host is invalid.
    PrometheusConnectionError: If the connection to the Prometheus server fails.
  """
  target_url = format_prometheus_url(port, host=host, url=url)
  try:
    with urllib.request.urlopen(target_url, timeout=2) as response:
      content = response.read().decode("utf-8")
      return list(text_string_to_metric_families(content))
  except Exception as e:
    target_desc = format_prometheus_target_desc(port, target_url=target_url)
    raise PrometheusConnectionError(
        f"Failed to scrape Prometheus {target_desc}: {e}"
    ) from e


ORBAX_SHORT_TO_LONG_MAP = immutabledict({
    "orbax_write_size": "/jax/orbax/write/gbytes",
    "orbax_write_throughput": "/jax/orbax/write/gbytes_per_sec",
    "orbax_write_blocking_throughput": (
        "/jax/orbax/write/blocking_gbytes_per_sec"
    ),
    "orbax_write_replicated_array_size": "/jax/orbax/write/replicated_array_gb",
    "orbax_write_sharded_array_size": "/jax/orbax/write/sharded_array_gb",
    "orbax_write_start_count": "/jax/orbax/write/start",
    "orbax_write_async_start_count": "/jax/orbax/write/async/start",
    "orbax_write_success_count": "/jax/orbax/write/success",
    "orbax_write_preemption_count": "/jax/orbax/write/preemption",
    "orbax_write_storage_type": "/jax/orbax/write/storage_type",
    "orbax_write_directory_creation_duration": (
        "/jax/orbax/write/directory_creation_secs"
    ),
    "orbax_write_async_directory_creation_duration": (
        "/jax/orbax/write/async_directory_creation_secs"
    ),
    "orbax_write_checkpoint_start_sync_duration": (
        "/jax/orbax/write/checkpoint_start_sync_duration_secs"
    ),
    "checkpoint_write_async_blocking_duration": (
        "/jax/checkpoint/write/async/blocking_duration_secs"
    ),
    "checkpoint_write_async_total_duration": (
        "/jax/checkpoint/write/async/total_duration_secs"
    ),
    "checkpoint_write_async_commit_duration": (
        "/jax/checkpoint/write/async/commit_duration_sec"
    ),
    "checkpoint_write_async_thread_duration": (
        "/jax/checkpoint/write/async/thread_duration_sec"
    ),
    "checkpoint_write_async_commit_future_count": (
        "/jax/checkpoint/write/async/commit_future_count"
    ),
    "checkpoint_write_async_metadata_write_duration": (
        "/jax/checkpoint/write/async/metadata_write_duration_secs"
    ),
    "checkpoint_write_async_ocdbt_merge_duration": (
        "/jax/checkpoint/write/async/ocdbt_merge_duration_secs"
    ),
    "checkpoint_write_get_old_steps_duration": (
        "/jax/checkpoint/write/get_old_steps_duration_secs"
    ),
    "checkpoint_write_old_steps_examined_count": (
        "/jax/checkpoint/write/old_steps_examined_count"
    ),
    "checkpoint_write_wait_for_previous_duration": (
        "/jax/checkpoint/write/wait_for_prev_duration_secs"
    ),
    "checkpoint_write_preemption_duration_saved": (
        "/jax/checkpoint/write/preempt/duration_saved_secs"
    ),
    "checkpoint_write_remove_steps_duration": (
        "/jax/checkpoint/write/remove_steps_duration_secs"
    ),
    "checkpoint_write_duration_since_last_checkpoint": (
        "/jax/checkpoint/write/duration_since_last_checkpoint_secs"
    ),
    "orbax_read_start_count": "/jax/orbax/read/start",
    "orbax_read_async_start_count": "/jax/orbax/read/async/start",
    "orbax_read_async_blocking_duration": (
        "/jax/orbax/read/async/blocking_duration_secs"
    ),
    "orbax_read_total_duration": "/jax/orbax/read/total_duration_secs",
    "orbax_read_worker_io_requested_size": (
        "/jax/orbax/read/worker/io/requested/gbytes"
    ),
    "orbax_read_worker_io_requested_throughput": (
        "/jax/orbax/read/worker/io/requested/throughput/gbytes_per_sec"
    ),
    "orbax_read_storage_type": "/jax/orbax/read/storage_type",
})

PYGRAIN_SHORT_TO_LONG_MAP = immutabledict({
    "pygrain_dataset_next_duration": "/grain/python/dataset/next_duration_ns",
    "pygrain_dataset_prefetch_buffer_ready_count": (
        "/grain/python/dataset/prefetch_buffer_ready_count"
    ),
    "pygrain_data_sources_read_size": "/grain/python/data_sources/bytes_read",
    "pygrain_dataset_source_read_duration": (
        "/grain/python/dataset/source_read_time_ns"
    ),
    "pygrain_dataloader_iterator_get_next_duration": (
        "/grain/python/data_loader/iterator_get_next"
    ),
})


COLUMN_TO_LABEL_MAP = immutabledict({
    "Host": "host",
    "Storage Type": "storage_type",
    "Source": "source",
})


METRIC_VALUE_HEADERS = immutabledict({
    # JAX/Orbax Scalar Metrics
    "orbax_write_size": "Size",
    "orbax_write_throughput": "Throughput",
    "orbax_write_blocking_throughput": "Blocking Throughput",
    "orbax_write_replicated_array_size": "Replicated Array Size",
    "orbax_write_sharded_array_size": "Sharded Array Size",
    "orbax_write_start_count": "Events",
    "orbax_write_async_start_count": "Events",
    "orbax_write_success_count": "Events",
    "orbax_write_preemption_count": "Events",
    "orbax_write_storage_type": "Events",
    "checkpoint_write_async_commit_future_count": "IO Tasks",
    "checkpoint_write_old_steps_examined_count": "Count",
    "orbax_write_tfhub_path_success": "Events",
    "orbax_read_start_count": "Events",
    "orbax_read_async_start_count": "Events",
    "orbax_read_worker_io_requested_size": "IO Requested Size",
    "orbax_read_worker_io_requested_throughput": "IO Requested Throughput",
    "orbax_read_storage_type": "Events",
    # Pygrain Scalar Metrics
    "pygrain_data_sources_read_size": "Read Size",
    "pygrain_dataloader_iterator_get_next_duration": "Events",
})


METRIC_COLUMNS = immutabledict({
    # Orbax Metrics
    "orbax_write_size": [],
    "orbax_write_throughput": [],
    "orbax_write_blocking_throughput": [],
    "orbax_write_replicated_array_size": [],
    "orbax_write_sharded_array_size": [],
    "orbax_write_start_count": [],
    "orbax_write_async_start_count": [],
    "orbax_write_success_count": [],
    "orbax_write_preemption_count": [],
    "orbax_write_storage_type": ["Storage Type"],
    "orbax_write_directory_creation_duration": [],
    "orbax_write_async_directory_creation_duration": [],
    "orbax_write_checkpoint_start_sync_duration": [],
    "checkpoint_write_async_blocking_duration": ["Storage Type"],
    "checkpoint_write_async_total_duration": ["Storage Type"],
    "checkpoint_write_async_commit_duration": [],
    "checkpoint_write_async_thread_duration": [],
    "checkpoint_write_async_commit_future_count": [],
    "checkpoint_write_async_metadata_write_duration": [],
    "checkpoint_write_async_ocdbt_merge_duration": [],
    "checkpoint_write_get_old_steps_duration": [],
    "checkpoint_write_old_steps_examined_count": [],
    "checkpoint_write_wait_for_previous_duration": [],
    "checkpoint_write_preemption_duration_saved": [],
    "checkpoint_write_remove_steps_duration": [],
    "checkpoint_write_duration_since_last_checkpoint": [],
    "orbax_read_start_count": [],
    "orbax_read_async_start_count": [],
    "orbax_read_async_blocking_duration": [],
    "orbax_read_total_duration": ["Storage Type"],
    "orbax_read_worker_io_requested_size": ["Storage Type"],
    "orbax_read_worker_io_requested_throughput": ["Storage Type"],
    "orbax_read_storage_type": ["Storage Type"],
    # Pygrain Metrics
    "pygrain_dataset_next_duration": [],
    "pygrain_dataset_prefetch_buffer_ready_count": [],
    "pygrain_data_sources_read_size": ["Source"],
    "pygrain_dataset_source_read_duration": ["Source"],
    "pygrain_dataloader_iterator_get_next_duration": [],
})


def __getattr__(name: str):
  if name == "VALID_METRICS":
    # pylint: disable=g-import-not-at-top
    from tpu_info import registry  # pyrefly: ignore[missing-module-attribute]
    return registry.MetricRegistry().get_all_metric_names()
  if name == "METRIC_FILTER_SCHEMA":
    # pylint: disable=g-import-not-at-top
    from tpu_info import registry  # pyrefly: ignore[missing-module-attribute]
    return registry.MetricRegistry().get_all_filter_schemas()
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


ORBAX_PROMETHEUS_DEFAULT_PORT = 9431
PYGRAIN_PROMETHEUS_DEFAULT_PORT = 9431

ORBAX_METRIC_PREFIXES = (
    "jax_orbax_write_",
    "jax_checkpoint_write_",
    "jax_orbax_read_",
)


def get_orbax_metrics() -> list[Metric]:
  """Fetches Orbax metrics from local Prometheus server.

  Returns:
    A list of Metric objects matching Orbax prefixes.

  Raises:
    PrometheusConnectionError: If the connection to the Prometheus server fails.
  """
  port_str = os.environ.get("ORBAX_PROMETHEUS_PORT")
  if port_str:
    try:
      port = int(port_str)
    except ValueError:
      port = ORBAX_PROMETHEUS_DEFAULT_PORT
  else:
    port = ORBAX_PROMETHEUS_DEFAULT_PORT

  host_str = os.environ.get("ORBAX_PROMETHEUS_HOST")
  if host_str:
    all_metrics = scrape_prometheus(port, host=host_str)
  else:
    all_metrics = scrape_prometheus(port)
  return [m for m in all_metrics if m.name.startswith(ORBAX_METRIC_PREFIXES)]


PYGRAIN_METRIC_PREFIXES = ("grain_python_",)


def get_pygrain_metrics() -> list[Metric]:
  """Fetches Pygrain metrics from local Prometheus server.

  Returns:
    A list of Metric objects matching Pygrain prefixes.

  Raises:
    PrometheusConnectionError: If the connection to the Prometheus server fails.
  """
  port_str = os.environ.get("PYGRAIN_PROMETHEUS_PORT")
  if port_str:
    try:
      port = int(port_str)
    except ValueError:
      port = PYGRAIN_PROMETHEUS_DEFAULT_PORT
  else:
    port = PYGRAIN_PROMETHEUS_DEFAULT_PORT

  host_str = os.environ.get("PYGRAIN_PROMETHEUS_HOST")
  if host_str:
    all_metrics = scrape_prometheus(port, host=host_str)
  else:
    all_metrics = scrape_prometheus(port)
  return [m for m in all_metrics if m.name.startswith(PYGRAIN_METRIC_PREFIXES)]


def get_chip_usage_new(
    chip_type: device.TpuChip, addr: str = "localhost:8431"
) -> list[Usage]:
  """Gets usage statistics for all attached TPU devices.

  Args:
    chip_type: TPU chip version. Determines how metrics are interpreted.
    addr: GRPC address of libtpu metrics server.

  Returns:
    List of usage statistics for each TPU device.
  """
  channel = grpc.secure_channel(addr, grpc.local_channel_credentials())
  client = tpu_metrics_grpc.RuntimeMetricServiceStub(channel)

  def sorted_metric_response(
      metric_name: MetricName,
  ) -> list[tpu_metrics.Metric]:
    # Manually annotate type until GRPC supports annotations
    # See https://github.com/grpc/grpc/issues/29041
    resp: tpu_metrics.MetricResponse = client.GetRuntimeMetric(
        tpu_metrics.MetricRequest(metric_name=metric_name.value)
    )
    return sorted(resp.metric.metrics, key=lambda m: m.attribute.value.int_attr)

  totals = sorted_metric_response(MetricName.TOTAL_MEMORY)
  usages = sorted_metric_response(MetricName.MEMORY_USAGE)
  duty_cycle_pct = sorted_metric_response(MetricName.DUTY_CYCLE_PCT)

  # Duty cycle is always measured per-chip, while memory is measured per-core.
  # Repeat if necessary so these responses are the same length.
  duty_cycle_pct_per_core = duty_cycle_pct

  assert (
      len(totals) == len(usages) == len(duty_cycle_pct_per_core)
  ), "Metrics not found for all chips"

  return [
      Usage(
          u.attribute.value.int_attr,
          u.gauge.as_int,
          t.gauge.as_int,
          d.gauge.as_double,
      )
      for u, t, d in zip(usages, totals, duty_cycle_pct_per_core)
  ]


def get_chip_usage(
    chip_type: device.TpuChip | None, addr: str = "localhost:8431"
) -> list[Usage]:
  """Gets usage statistics for all attached TPU devices.

  Args:
    chip_type: TPU chip version. Determines how metrics are interpreted.
    addr: GRPC address of libtpu metrics server.

  Returns:
    List of usage statistics for each TPU device.
  """
  channel = grpc.secure_channel(addr, grpc.local_channel_credentials())
  client = tpu_metrics_grpc.RuntimeMetricServiceStub(channel)

  def sorted_metric_response(
      metric_name: MetricName,
  ) -> list[tpu_metrics.Metric]:
    # Manually annotate type until GRPC supports annotations
    # See https://github.com/grpc/grpc/issues/29041
    resp: tpu_metrics.MetricResponse = client.GetRuntimeMetric(
        tpu_metrics.MetricRequest(metric_name=metric_name.value)
    )
    return sorted(resp.metric.metrics, key=lambda m: m.attribute.value.int_attr)

  totals = sorted_metric_response(MetricName.TOTAL_MEMORY)
  usages = sorted_metric_response(MetricName.MEMORY_USAGE)
  duty_cycle_pct = sorted_metric_response(MetricName.DUTY_CYCLE_PCT)

  # Duty cycle is always measured per-chip, while memory is measured per-core.
  # Repeat if necessary so these responses are the same length.
  devices_per_chip = (
      chip_type.value.devices_per_chip if chip_type is not None else 1
  )
  duty_cycle_pct_per_core = list(
      itertools.chain.from_iterable(
          itertools.repeat(d, devices_per_chip)
          for d in duty_cycle_pct
      )
  )

  assert (
      len(totals) == len(usages) == len(duty_cycle_pct_per_core)
  ), "Metrics not found for all chips"

  return [
      Usage(
          u.attribute.value.int_attr,
          u.gauge.as_int,
          t.gauge.as_int,
          d.gauge.as_double,
      )
      for u, t, d in zip(usages, totals, duty_cycle_pct_per_core)
  ]


def get_runtime_hbm_utilization(
    addr: str = "localhost:8431",
) -> list[tuple[int, float]]:
  """Gets HBM bandwidth utilization for all attached TPU devices.

  Args:
    addr: gRPC address of the runtime metrics service.

  Returns:
    A list of tuples, where each tuple contains the device ID and the HBM
    bandwidth utilization (as a float).
  """
  channel = grpc.secure_channel(addr, grpc.local_channel_credentials())
  client = tpu_metrics_grpc.RuntimeMetricServiceStub(channel)
  resp = client.GetRuntimeMetric(
      tpu_metrics.MetricRequest(metric_name=MetricName.HBM_BW_UTIL.value)
  )
  return [
      (m.attribute.value.int_attr, m.gauge.as_double)
      for m in sorted(
          resp.metric.metrics, key=lambda m: m.attribute.value.int_attr
      )
  ]


def get_tensorcore_idle_duration(
    addr: str = "localhost:8431",
) -> list[tuple[int, float]]:
  """Gets TensorCore idle duration for all attached TPU devices.

  Args:
    addr: gRPC address of the runtime metrics service.

  Returns:
    A list of tuples, where each tuple contains the device ID and the TensorCore
    idle duration (as a float).
  """
  channel = grpc.secure_channel(addr, grpc.local_channel_credentials())
  client = tpu_metrics_grpc.RuntimeMetricServiceStub(channel)
  resp = client.GetRuntimeMetric(
      tpu_metrics.MetricRequest(
          metric_name=MetricName.TENSORCORE_IDLE_DURATION.value
      )
  )
  return [
      (m.attribute.value.int_attr, m.gauge.as_double)
      for m in sorted(
          resp.metric.metrics, key=lambda m: m.attribute.value.int_attr
      )
  ]


def get_hlo_queue_size(
    chip_type: device.TpuChip,
    addr: str = "localhost:8431",
) -> list[HloQueueSize]:
  """Gets HLO queue size statistics for all attached TPU devices.

  Args:
    chip_type: TPU chip version.
    addr: GRPC address of libtpu metrics server.

  Returns:
    List of HLO queue size statistics for each TPU device.
  """
  channel = grpc.secure_channel(addr, grpc.local_channel_credentials())
  client = tpu_metrics_grpc.RuntimeMetricServiceStub(channel)

  resp: tpu_metrics.MetricResponse = client.GetRuntimeMetric(
      tpu_metrics.MetricRequest(metric_name=MetricName.HLO_QUEUE_SIZE.value)
  )
  # Create list of results then later sort the results
  results = []
  for metric in resp.metric.metrics:
    # Note: getting the device_id differs from other metrics (like MEMORY_USAGE)
    for attr in metric.attribute.value.kvlist_attr.attributes:
      # Has at least device_ordinal and core_type as attributes.
      if attr.key == "device_ordinal":
        value_type = attr.value.WhichOneof("attr")
        if value_type == "string_attr":  # Newer libtpu versions use string_attr
          string_value = attr.value.string_attr
          # Expects to be an integer (no decimal point).
          if string_value.isdigit():
            device_id = int(string_value)
          else:  # Should not happen presumably.
            raise ValueError(
                f"device_ordinal string_attr is not a digit: {string_value}"
            )
        elif value_type == "int_attr":  # Older libtpu version uses int_attr
          device_id = attr.value.int_attr
        else:
          raise TypeError(
              f"Unexpected type for device_ordinal attribute: {value_type}"
          )

        results.append(
            HloQueueSize(
                device_id,
                metric.gauge.as_int,
            )
        )
        break

  sorted_results = sorted(results, key=lambda r: r.device_id)
  return sorted_results


def get_hlo_exec_timing(
    chip_type: device.TpuChip,
    addr: str = "localhost:8431",
) -> list[HloExecutionTiming]:
  """Gets HLO execution timing statistics for all attached TPU devices.

  Args:
    chip_type: TPU chip version.
    addr: GRPC address of libtpu metrics server.

  Returns:
    List of HLO execution timing statistics for each TPU device.
  """
  channel = grpc.secure_channel(addr, grpc.local_channel_credentials())
  client = tpu_metrics_grpc.RuntimeMetricServiceStub(channel)

  resp: tpu_metrics.MetricResponse = client.GetRuntimeMetric(
      tpu_metrics.MetricRequest(
          metric_name=MetricName.HLO_EXECUTION_TIMING_DISTRIBUTION_MICROSECONDS.value
      )
  )

  hlo_exec_timings = []
  for metric in resp.metric.metrics:
    # Note: getting the device_id differs from other metrics (like MEMORY_USAGE)
    for attr in metric.attribute.value.kvlist_attr.attributes:
      # Has at least device_ordinal and core_type as attributes.
      if attr.key == "device_ordinal":
        value_type = attr.value.WhichOneof("attr")
        if value_type == "string_attr":  # Newer libtpu versions use string_attr
          string_value = attr.value.string_attr
          # Expects to be an integer (no decimal point).
          if string_value.isdigit():
            device_id = int(string_value)
          else:  # Should not happen presumably.
            raise ValueError(
                f"device_ordinal string_attr is not a digit: {string_value}"
            )
        elif value_type == "int_attr":  # Older libtpu version uses int_attr
          device_id = attr.value.int_attr
        else:
          raise TypeError(
              f"Unexpected type for device_ordinal attribute: {value_type}"
          )

        distribution = metric.distribution
        bucket = list(distribution.bucket_counts)
        count = distribution.count
        if count == 0:
          # Use 1.0 as default fallback for percentiles when there are no data
          # to prevent ZeroDivisionError and match get_transfer_latency.
          hlo_exec_timings.append(
              HloExecutionTiming(
                  device_id,
                  distribution.mean,
                  1.0,
                  1.0,
                  1.0,
                  1.0,
              )
          )
          break

        scale = distribution.bucket_options.exponential_buckets.scale
        growth_factor = (
            distribution.bucket_options.exponential_buckets.growth_factor
        )
        p50_count = int(count * 0.5)
        p90_count = int(count * 0.9)
        p95_count = int(count * 0.95)
        p999_count = int(count * 0.999)

        p50 = _get_percentile(p50_count, count, bucket, scale, growth_factor)
        p90 = _get_percentile(p90_count, count, bucket, scale, growth_factor)
        p95 = _get_percentile(p95_count, count, bucket, scale, growth_factor)
        p999 = _get_percentile(p999_count, count, bucket, scale, growth_factor)

        hlo_exec_timings.append(
            HloExecutionTiming(
                device_id,
                distribution.mean,
                p50,
                p90,
                p95,
                p999,
            )
        )
        break

  return sorted(hlo_exec_timings, key=lambda x: x.device_id)


def _get_percentile(
    percentile_count: int,
    total_count: int,
    buckets: list[int],
    scale: float,
    growth_factor: float,
) -> float:
  """Gets a percentile value from a distribution."""
  if total_count == 0:
    # Fallback to 1.0 if there are no data to avoid division by zero.
    return 1.0
  for i in range(len(buckets) - 1, 0, -1):
    total_count -= buckets[i]
    if total_count <= percentile_count:
      delta = percentile_count - total_count
      lower_bound = scale * (growth_factor ** (i - 1))
      return lower_bound * (1 + (delta / buckets[i]) * (growth_factor - 1))
  return 1


def get_transfer_latency(
    metric_arg: str,
    addr: str = "localhost:8431",
    filters: dict[str, Any] | None = None,
) -> list[TransferLatencyDistribution]:
  """Gets latency statistics for all attached TPU devices based on the metric name.

  Args:
    metric_arg: Metric name to fetch.
    addr: GRPC address of libtpu metrics server.
    filters: Optional filters to apply to the metric request. Currently unused.

  Returns:
    List of latency statistics for each TPU device.
  """
  channel = grpc.secure_channel(addr, grpc.local_channel_credentials())
  client = tpu_metrics_grpc.RuntimeMetricServiceStub(channel)

  metric_name = LIBTPU_METRIC_MAP[metric_arg]
  resp: tpu_metrics.MetricResponse = client.GetRuntimeMetric(
      tpu_metrics.MetricRequest(metric_name=metric_name)
  )

  # Group metrics by transfer/buffer size.
  grouped_metrics = {}
  for metric in resp.metric.metrics:
    attributes = metric.attribute.value.kvlist_attr.attributes
    transfer_size = "N/A"
    for attr in attributes:
      if attr.key == "buffer-size":
        transfer_size = attr.value.string_attr
        break
    if transfer_size == "N/A" and attributes:
      transfer_size = attributes[0].value.string_attr

    if transfer_size not in grouped_metrics:
      grouped_metrics[transfer_size] = []
    grouped_metrics[transfer_size].append(metric)

  latency_distributions = []

  # Summing over buckets then calculating percentiles (to match Monarch) and is
  # more mathematically sound than averaging the percentiles.
  for transfer_size, metrics_list in grouped_metrics.items():
    if not metrics_list:
      continue

    first_dist = metrics_list[0].distribution
    scale = first_dist.bucket_options.exponential_buckets.scale
    growth_factor = first_dist.bucket_options.exponential_buckets.growth_factor
    num_buckets = len(first_dist.bucket_counts)

    total_count = 0
    total_buckets = [0] * num_buckets

    for m in metrics_list:
      dist = m.distribution
      total_count += dist.count
      for i in range(num_buckets):
        if i < len(dist.bucket_counts):
          total_buckets[i] += dist.bucket_counts[i]

    if total_count == 0:
      latency_distributions.append(
          TransferLatencyDistribution(transfer_size, 1.0, 1.0, 1.0, 1.0)
      )
      continue

    p50_count = int(total_count * 0.5)
    p90_count = int(total_count * 0.9)
    p95_count = int(total_count * 0.95)
    p999_count = int(total_count * 0.999)

    p50 = _get_percentile(
        percentile_count=p50_count,
        total_count=total_count,
        buckets=total_buckets,
        scale=scale,
        growth_factor=growth_factor,
    )
    p90 = _get_percentile(
        percentile_count=p90_count,
        total_count=total_count,
        buckets=total_buckets,
        scale=scale,
        growth_factor=growth_factor,
    )
    p95 = _get_percentile(
        percentile_count=p95_count,
        total_count=total_count,
        buckets=total_buckets,
        scale=scale,
        growth_factor=growth_factor,
    )
    p999 = _get_percentile(
        percentile_count=p999_count,
        total_count=total_count,
        buckets=total_buckets,
        scale=scale,
        growth_factor=growth_factor,
    )

    latency_distributions.append(
        TransferLatencyDistribution(
            transfer_size,
            p50,
            p90,
            p95,
            p999,
        )
    )

  return latency_distributions


def get_tpuz_info(
    addr: str = "localhost:8431",
    include_hlo_info: bool = False,
) -> list[CoreState]:
  """Gets TPUz info from libtpu and parses it into CoreState objects.

  Args:
    addr: GRPC address of libtpu metrics server.
    include_hlo_info: Whether to include HLO info in the response. This can be
      computationally expensive so it is disabled by default.

  Returns:
    List of CoreState objects, one for each TPU core.
  """
  channel = grpc.secure_channel(addr, grpc.local_channel_credentials())
  client = tpu_metrics_grpc.RuntimeMetricServiceStub(channel)
  status_request = tpu_metrics.GetTpuRuntimeStatusRequest(
      include_hlo_info=include_hlo_info
  )
  response = client.GetTpuRuntimeStatus(status_request)

  core_states = []
  # The map keys are global core IDs. Iterate in sorted order for consistency.
  for core_id in sorted(response.core_states.keys()):
    core_summary = response.core_states[core_id]

    # Parse sequencer information.
    sequencers = []
    for seq_info in core_summary.sequencer_info:
      sequencers.append(
          SequencerState(
              sequencer_type=tpu_telemetry_pb2.TpuSequencerTypeProto.Name(
                  seq_info.sequencer_type
              ),
              sequencer_index=seq_info.sequencer_index,
              pc=seq_info.pc,
              tag=seq_info.tag,
              tracemark=seq_info.tracemark,
              program_id=seq_info.program_id,
              run_id=seq_info.run_id,
              hlo_location=(
                  seq_info.hlo_location
                  if seq_info.HasField("hlo_location")
                  else None
              ),
              hlo_detailed_info=(
                  seq_info.hlo_detailed_info
                  if seq_info.HasField("hlo_detailed_info")
                  else None
              ),
          )
      )

    queued_programs = []
    for prog_info in core_summary.queued_program_info:
      queued_programs.append(
          QueuedProgram(
              run_id=prog_info.run_id,
              launch_id=prog_info.launch_id,
              program_fingerprint=prog_info.program_fingerprint.hex(),
          )
      )

    # Parse core information.
    core_state = CoreState(
        global_core_id=core_id,
        chip_id=core_summary.core_id.chip_id,
        core_on_chip_index=core_summary.core_id.core_on_chip.index,
        core_type=tpu_telemetry_pb2.TpuCoreTypeProto.Name(
            core_summary.core_id.core_on_chip.type
        ),
        xdb_server=core_summary.xdb_server_running,
        sequencer_states=sequencers,
        program_fingerprint=core_summary.program_fingerprint.hex(),
        error_message=(
            core_summary.error_message if core_summary.HasField("error_message")
            else None
        ),
        queued_programs=queued_programs,
    )
    core_states.append(core_state)

  return core_states

