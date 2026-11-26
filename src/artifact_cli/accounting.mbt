///|
priv struct InventoryRow {
  mut tensor_count : Int
  mut unknown_tensor_count : Int
  mut stored_elements : UInt64?
  mut known_payload_bytes : UInt64?
}

///|
fn new_row() -> InventoryRow {
  {
    tensor_count: 0,
    unknown_tensor_count: 0,
    stored_elements: Some(0UL),
    known_payload_bytes: Some(0UL),
  }
}

///|
fn plus(total : UInt64?, value : UInt64) -> UInt64? {
  match total {
    Some(sum) if sum <= 18446744073709551615UL - value => Some(sum + value)
    _ => None
  }
}

///|
fn InventoryRow::record(self : InventoryRow, tensor : @gguf.Tensor) -> Unit {
  self.tensor_count += 1
  self.stored_elements = plus(self.stored_elements, tensor.element_count)
  match tensor.byte_size {
    Some(value) =>
      self.known_payload_bytes = plus(self.known_payload_bytes, value)
    None => self.unknown_tensor_count += 1
  }
}

///|
fn InventoryRow::payload(self : InventoryRow) -> UInt64? {
  if self.unknown_tensor_count == 0 {
    self.known_payload_bytes
  } else {
    None
  }
}

///|
fn InventoryRow::json(self : InventoryRow) -> Json {
  {
    "tensor_count": Json(self.tensor_count),
    "unknown_tensor_count": Json(self.unknown_tensor_count),
    "stored_elements": optional_exact(self.stored_elements),
    "known_payload_bytes": optional_exact(self.known_payload_bytes),
    "payload_bytes": optional_exact(self.payload()),
  }
}

///|
// This is only a grouping convention; unsupported architectures may use
// other naming conventions. It does not imply planner or layer support.
fn block_label(name : String) -> String {
  guard name.strip_prefix("blk.") is Some(rest) &&
    rest.split_once(".") is Some((number, leaf)) else {
    return "non_block"
  }
  if number.length() == 0 ||
    leaf.length() == 0 ||
    (number.length() > 1 && number[0] == '0') {
    return "non_block"
  }
  for ch in number.iter() {
    if ch < '0' || ch > '9' {
      return "non_block"
    }
  }
  "blk." + number.to_owned()
}

///|
fn inventory_json(scan : @nativeio.Scan, parts : Array[@nativeio.Part]) -> Json {
  let types : Map[Int, InventoryRow] = Map([])
  let blocks : Map[String, InventoryRow] = Map([])
  let all = new_row()
  for tensor in scan.model.tensors {
    all.record(tensor)
    let by_type = match types.get(tensor.type_id) {
      Some(row) => row
      None => {
        let row = new_row()
        types[tensor.type_id] = row
        row
      }
    }
    by_type.record(tensor)
    let label = block_label(tensor.name)
    let by_block = match blocks.get(label) {
      Some(row) => row
      None => {
        let row = new_row()
        blocks[label] = row
        row
      }
    }
    by_block.record(tensor)
  }
  let mut header_bytes = 0UL
  let files = []
  let mut cursor = 0
  for i, part in parts {
    let header = if part.data_offset > part.file_size {
      part.file_size
    } else {
      part.data_offset
    }
    header_bytes += header
    let row = new_row()
    for j in cursor..<(cursor + part.tensor_count) {
      row.record(scan.model.tensors[j])
    }
    cursor += part.tensor_count
    let non_payload = match row.payload() {
      Some(bytes) => Some(part.file_size - header - bytes)
      None => None
    }
    let entry : Json = {
      "index": Json(i + 1),
      "path": Json(part.path),
      "file_size": exact(part.file_size),
      "data_offset": exact(part.data_offset),
      "header_region_bytes": exact(header),
      "data_region_non_payload_bytes": optional_exact(non_payload),
      "inventory": row.json(),
      "io": io_json(part.io),
    }
    files.push(entry)
  }
  let type_entries = []
  for id, row in types {
    let entry : Json = {
      "type_id": Json(id),
      "type_name": Json(@gguf.tensor_type_name(id)),
      "inventory": row.json(),
    }
    type_entries.push((id, entry))
  }
  type_entries.sort_by(fn(a, b) { a.0.compare(b.0) })
  let block_entries : Map[String, Json] = Map([])
  for name, row in blocks {
    block_entries[name] = row.json()
  }
  let non_payload = match all.payload() {
    Some(bytes) => Some(scan.model.file_size - header_bytes - bytes)
    None => None
  }
  {
    "total": all.json(),
    "header_region_bytes": exact(header_bytes),
    "data_region_non_payload_bytes": optional_exact(non_payload),
    "by_storage_type": Json::array(type_entries.map(entry => entry.1)),
    "by_name_group": Json::object(block_entries),
    "files": Json::array(files),
    "scope": "serialized weights only; header region includes alignment to the tensor section; other data-region bytes are gaps/padding/trailing bytes, not runtime RAM/VRAM",
  }
}
