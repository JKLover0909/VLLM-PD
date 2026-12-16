import { useEffect, useRef, useState } from "react";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Label } from "@/components/ui/label";

function LookupInput({ field, value, onChange, onLookup, onError }) {
  const [options, setOptions] = useState([]);
  const [open, setOpen] = useState(false);
  const [inputValue, setInputValue] = useState(value || "");
  const [lastValid, setLastValid] = useState(value || "");
  const knownOptions = useRef(new Map());
  const timerRef = useRef(null);

  const isMulti = field.name === "department_id" || field.source === "departments";

  useEffect(() => {
    setInputValue(value || "");
    setLastValid(value || "");
  }, [value]);

  const getItemValue = (item) => {
    return String(item.value ?? item.code ?? item.name ?? "");
  };

  const formatOptionLabel = (item) => {
    if (item.code && item.name) {
      return `${item.code} — ${item.name}`;
    }
    return item.label || item.value || "";
  };

  const fetchOptions = async (query = "") => {
    try {
      const r = await onLookup(field.source, query || "");
      const items = r?.response || r || [];
      setOptions(items);
      items.forEach((item) => {
        const val = getItemValue(item);
        if (val) knownOptions.current.set(val, item);
      });
    } catch {
      onError?.("Lỗi hệ thống, thử lại");
    }
  };

  useEffect(() => {
    fetchOptions("");
  }, []);

  const handleFocus = () => {
    setOpen(true);
    fetchOptions(inputValue || "");
  };

  const handleInputChange = (event) => {
    const query = event.target.value;
    setInputValue(query);
    setOpen(true);
    clearTimeout(timerRef.current);
    timerRef.current = setTimeout(() => {
      const q = isMulti ? query.split(",").pop().trim() : query.trim();
      fetchOptions(q);
    }, 300);
  };

  const findOption = (tok) => {
    const t = tok.trim().toLowerCase();
    if (!t) return null;
    for (const item of knownOptions.current.values()) {
      const val = getItemValue(item).toLowerCase();
      const code = String(item.code ?? "").toLowerCase();
      const name = String(item.name ?? "").toLowerCase();
      const label = String(item.label ?? "").toLowerCase();
      const formatted = formatOptionLabel(item).toLowerCase();
      if (t === val || t === code || t === name || t === label || t === formatted) {
        return item;
      }
    }
    return null;
  };

  const handleSelect = (item) => {
    const itemVal = getItemValue(item);
    if (isMulti) {
      const rawTokens = (inputValue || "")
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      const validExisting = rawTokens.filter((t) => {
        const match = findOption(t);
        return match !== null && getItemValue(match) !== itemVal;
      });
      let nextTokens;
      if (rawTokens.some((t) => {
        const match = findOption(t);
        return (match && getItemValue(match) === itemVal) || t === itemVal;
      })) {
        nextTokens = validExisting;
      } else {
        nextTokens = [...validExisting, itemVal];
      }
      const nextVal = nextTokens.join(",");
      setInputValue(nextVal);
      setLastValid(nextVal);
      onChange(nextVal);
    } else {
      setInputValue(itemVal);
      setLastValid(itemVal);
      onChange(itemVal);
      setOpen(false);
    }
  };

  const handleBlur = () => {
    const trimmed = inputValue.trim();
    if (!trimmed) {
      setInputValue("");
      setLastValid("");
      onChange("");
      setOpen(false);
      return;
    }
    if (trimmed === lastValid.trim()) {
      setInputValue(lastValid);
      setOpen(false);
      return;
    }
    if (isMulti) {
      const tokens = trimmed.split(",").map((s) => s.trim()).filter(Boolean);
      const matched = tokens.map((tok) => findOption(tok));
      if (matched.every(Boolean) && matched.length > 0) {
        const canonicalVal = matched.map((item) => getItemValue(item)).join(",");
        setInputValue(canonicalVal);
        setLastValid(canonicalVal);
        onChange(canonicalVal);
      } else {
        setInputValue(lastValid);
        onChange(lastValid);
      }
    } else {
      const matched = findOption(trimmed);
      if (matched) {
        const canonicalVal = getItemValue(matched);
        setInputValue(canonicalVal);
        setLastValid(canonicalVal);
        onChange(canonicalVal);
      } else {
        setInputValue(lastValid);
        onChange(lastValid);
      }
    }
    setOpen(false);
  };

  return (
    <div className="space-y-1">
      <Input
        value={inputValue}
        placeholder={field.label}
        onFocus={handleFocus}
        onChange={handleInputChange}
        onBlur={handleBlur}
      />
      {open && options.length > 0 && (
        <div className="border rounded-md p-1 max-h-48 overflow-y-auto space-y-1 bg-background">
          {options.map((option) => {
            const optVal = getItemValue(option);
            const label = formatOptionLabel(option);
            const isSelected = isMulti
              ? (inputValue || "").split(",").map((s) => s.trim()).includes(optVal)
              : inputValue === optVal;
            return (
              <button
                key={optVal || label}
                type="button"
                className={`w-full text-left px-2 py-1 text-sm rounded hover:bg-accent ${
                  isSelected ? "bg-accent font-medium" : ""
                }`}
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => handleSelect(option)}
              >
                {label}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}

export default function ActionForm() {
  const [values, setValues] = useState(() => Object.fromEntries(
    props.fields.map((field) => [field.name, props.initial?.[field.name] ?? field.default ?? ""]),
  ));
  const [errors, setErrors] = useState(props.errors || {});
  const [topError, setTopError] = useState("");
  const [waiting, setWaiting] = useState(false);
  const [submitted, setSubmitted] = useState(Boolean(props.submitted));

  const setValue = (name, value) => {
    setValues((old) => ({ ...old, [name]: value }));
    setErrors((old) => ({ ...old, [name]: undefined }));
  };

  const control = (field) => {
    const value = values[field.name] || "";
    if (field.source) {
      return (
        <LookupInput
          field={field}
          value={value}
          onChange={(next) => setValue(field.name, next)}
          onLookup={(source, query) => callAction({ name: "lookup", payload: { kind: source, q: query } })}
          onError={(msg) => setTopError(msg)}
        />
      );
    }
    if (field.type === "select") {
      return (
        <Select value={value || undefined} onValueChange={(next) => setValue(field.name, next)}>
          <SelectTrigger><SelectValue placeholder={field.label} /></SelectTrigger>
          <SelectContent>{(field.options || []).map((option) => <SelectItem key={option} value={option}>{field.option_labels?.[option] ?? option}</SelectItem>)}</SelectContent>
        </Select>
      );
    }
    if (field.type === "bool") {
      return <input type="checkbox" checked={Boolean(value)} onChange={(event) => setValue(field.name, event.target.checked)} />;
    }
    const type = field.type === "date" ? "date" : field.type === "int" ? "number" : "text";
    return <Input type={type} value={value} required={field.required} onChange={(event) => setValue(field.name, event.target.value)} />;
  };

  const submit = async () => {
    setWaiting(true);
    setTopError("");
    try {
      const r = await callAction({ name: "form_submit", payload: { kind: props.kind, values, action_id: props.action_id } });
      if (r.response == null) setTopError("Lỗi hệ thống, thử lại");
      else if (r.response.errors) setErrors(r.response.errors);
      else if (r.response.error) setTopError(r.response.message || "Lỗi hệ thống, thử lại");
      else if (r.response.pending) {
        setSubmitted(true);
        updateElement({ ...props, submitted: true });
      }
    } catch {
      setTopError("Lỗi hệ thống, thử lại");
    } finally {
      setWaiting(false);
    }
  };

  if (submitted) return <div>Đã tạo thẻ xác nhận, xem bên dưới.</div>;

  return (
    <div className="space-y-3">
      <h3>{props.title}</h3>
      {topError && <p role="alert">{topError}</p>}
      {errors._form && <p role="alert">{errors._form}</p>}
      {props.fields.map((field) => (
        <div key={field.name} className="space-y-1">
          <Label>{field.label}{field.required ? " *" : ""}</Label>
          {control(field)}
          {errors[field.name] && <p role="alert">{errors[field.name]}</p>}
        </div>
      ))}
      <div className="flex gap-2">
        <Button disabled={waiting} onClick={submit}>{props.submit_label}</Button>
        <Button variant="outline" onClick={() => deleteElement()}>{props.cancel_label}</Button>
      </div>
    </div>
  );
}
