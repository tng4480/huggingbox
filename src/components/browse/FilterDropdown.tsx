import { ChevronDown } from 'lucide-react';

interface FilterDropdownProps {
  options: {label: string; value: string}[];
  value: string;
  onChange: (value: string) => void;
  placeholder: string;
}

export default function FilterDropdown({options, value, onChange, placeholder}: FilterDropdownProps) {
  return (
    <label className="catalog-filter">
      <select aria-label={placeholder} value={value} onChange={e => onChange(e.target.value)}>
        {options.map(opt => <option key={opt.value} value={opt.value}>{opt.label}</option>)}
      </select>
      <ChevronDown size={16} strokeWidth={1.5} aria-hidden />
    </label>
  );
}
