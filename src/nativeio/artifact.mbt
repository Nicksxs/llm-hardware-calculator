///|
/// A file-local directory; tensor descriptors retain file-local offsets.
pub struct Part {
  path : String
  file_size : UInt64
  data_offset : UInt64
  tensor_count : Int
  io : IoStats
}

///|
/// A single GGUF or all the ordered files of a split GGUF. In a split model
/// model.data_offset is a placeholder; consumers must use parts instead.
pub struct Artifact {
  scan : Scan
  parts : Array[Part]
}

///|
fn part(path : String, scan : Scan) -> Part {
  {
    path,
    file_size: scan.model.file_size,
    data_offset: scan.model.data_offset,
    tensor_count: scan.model.tensors.length(),
    io: scan.io,
  }
}

///|
fn padded_index(index : Int) -> String {
  let number = index.to_string()
  "00000"[number.length():].to_owned() + number
}

///|
fn part_suffix(index : Int, count : Int) -> String {
  "-" + padded_index(index) + "-of-" + padded_index(count) + ".gguf"
}

///|
fn split_meta(model : @gguf.Model, key : String) -> UInt64? {
  @gguf.metadata_uint(model, "split." + key)
}

///|
fn add_size(a : UInt64, b : UInt64) -> Result[UInt64, String] {
  if b > 18446744073709551615UL - a {
    Err("split artifact exceeds UInt64 file size")
  } else {
    Ok(a + b)
  }
}

///|
/// Discover siblings only from the same-directory canonical suffix. Never use
/// filenames embedded in metadata, and never silently report a partial model.
pub fn inspect_artifact(
  path : String,
  limits : @gguf.Limits,
) -> Result[Artifact, String] {
  let initial = match inspect_file(path, limits) {
    Ok(scan) => scan
    Err(message) => return Err(path + ": " + message)
  }
  let model = initial.model
  let count = split_meta(model, "count").unwrap_or(0UL)
  let index = split_meta(model, "no").unwrap_or(0UL)
  let total = split_meta(model, "tensors.count")
  if count <= 1UL {
    if index != 0UL ||
      (total is Some(n) && n != model.tensors.length().to_uint64()) {
      return Err("inconsistent metadata on standalone GGUF")
    }
    return Ok({ scan: initial, parts: [part(path, initial)], })
  }
  // The aggregate directory and report are bounded, not just each shard.
  guard total is Some(declared_total) &&
    count <= 256UL &&
    index < count &&
    declared_total > 0UL &&
    declared_total <= limits.max_tensors.to_uint64() else {
    return Err("invalid split GGUF index/count/total (at most 256 shards)")
  }
  let n_parts = count.to_int()
  let suffix = part_suffix(index.to_int() + 1, n_parts)
  if !path.has_suffix(suffix) {
    return Err("split GGUF metadata does not match canonical filename: " + path)
  }
  let prefix = path[:path.length() - suffix.length()].to_owned()
  let first_path = prefix + part_suffix(1, n_parts)
  let first = if index == 0UL {
    initial
  } else {
    match inspect_file(first_path, limits) {
      Ok(scan) => scan
      Err(message) => return Err(first_path + ": " + message)
    }
  }
  guard @gguf.metadata_string(first.model, "general.architecture") is Some(arch) &&
    !arch.is_empty() else {
    return Err("first split GGUF shard is missing general.architecture")
  }
  let first_kv : Map[String, @gguf.Value] = Map([])
  for item in first.model.metadata {
    if item.key.has_prefix(arch + ".") ||
      item.key == "general.name" ||
      item.key == "general.architecture" {
      first_kv[item.key] = item.value
    }
  }
  let parts = []
  let tensors = []
  let names : Map[String, Bool] = Map([])
  let warnings = []
  let mut all_complete = true
  let mut total_size = 0UL
  let mut bytes_read = 0UL
  let mut read_calls = 0
  let mut max_read_end = 0UL
  let mut max_request = 0
  for i in 0..<n_parts {
    let filename = prefix + part_suffix(i + 1, n_parts)
    let scan = if i == 0 {
      first
    } else if i == index.to_int() {
      initial
    } else {
      match inspect_file(filename, limits) {
        Ok(scan) => scan
        Err(message) => return Err(filename + ": " + message)
      }
    }
    let current = scan.model
    if current.version != first.model.version ||
      split_meta(current, "count") != Some(count) ||
      split_meta(current, "no") != Some(i.to_uint64()) ||
      split_meta(current, "tensors.count") != total {
      return Err("inconsistent split GGUF metadata: " + filename)
    }
    if current.tensors.is_empty() && i != 0 {
      return Err("empty non-initial GGUF shard: " + filename)
    }
    for item in current.metadata {
      if (
          item.key.has_prefix(arch + ".") ||
          item.key == "general.name" ||
          item.key == "general.architecture"
        ) &&
        first_kv.get(item.key) != Some(item.value) {
        return Err(
          "split GGUF model metadata mismatch: " + filename + ": " + item.key,
        )
      }
    }
    for tensor in current.tensors {
      if names.contains(tensor.name) {
        return Err("duplicate tensor across GGUF shards: " + tensor.name)
      }
      if tensors.length().to_uint64() >= declared_total {
        return Err("more tensors than declared in split GGUF metadata")
      }
      names[tensor.name] = true
      tensors.push(tensor)
    }
    all_complete = all_complete && current.complete
    for warning in current.warnings {
      warnings.push("shard \{i + 1}: " + warning)
    }
    total_size = match add_size(total_size, current.file_size) {
      Ok(value) => value
      Err(message) => return Err(message)
    }
    bytes_read = match add_size(bytes_read, scan.io.bytes_read) {
      Ok(value) => value
      Err(message) => return Err(message)
    }
    if scan.io.read_calls > 2147483647 - read_calls {
      return Err("split GGUF I/O call count exceeds supported range")
    }
    read_calls += scan.io.read_calls
    max_read_end = if scan.io.max_read_end > max_read_end {
      scan.io.max_read_end
    } else {
      max_read_end
    }
    max_request = if scan.io.max_request > max_request {
      scan.io.max_request
    } else {
      max_request
    }
    parts.push(part(filename, scan))
  }
  if Some(tensors.length().to_uint64()) != total {
    return Err("split GGUF tensor total does not match the assembled inventory")
  }
  Ok({
    scan: {
      model: {
        ..first.model,
        file_size: total_size,
        data_offset: 0UL,
        tensors,
        complete: all_complete,
        warnings,
      },
      io: { read_calls, bytes_read, max_read_end, max_request, },
    },
    parts,
  })
}
