import type { MeetingLanguage } from "../../types";

const DEFAULT = "";

interface Props {
  /** `null` is the default chosen in Settings. */
  value: MeetingLanguage | null;
  onChange: (value: MeetingLanguage | null) => void;
  disabled?: boolean;
}

/**
 * What was spoken in one meeting. English-only meetings skip the Tamil models
 * and can use a faster English one, so the hint warns about the one costly
 * mistake: marking a mixed meeting as English.
 */
export function LanguageField({ value, onChange, disabled }: Props) {
  return (
    <label className="field">
      <span>Language spoken</span>
      <select
        value={value ?? DEFAULT}
        disabled={disabled}
        onChange={(e) => {
          const next = e.currentTarget.value;
          onChange(next === DEFAULT ? null : (next as MeetingLanguage));
        }}
      >
        <option value={DEFAULT}>Use the default in Settings</option>
        <option value="code-switched">Tamil, or Tamil + English</option>
        <option value="en">English only</option>
      </select>
      <span className="field-hint">
        {value === "en"
          ? "Faster, but any Tamil will come out wrong. You can change this and re-run later."
          : "Choose English only for faster processing when no Tamil was spoken."}
      </span>
    </label>
  );
}
