import { useEffect, useState } from 'react';
import { Search, X } from 'lucide-react';
import { useAppStore } from '../../stores/appStore';

export default function SearchBar() {
  const searchQuery = useAppStore(s => s.searchQuery);
  const setSearchQuery = useAppStore(s => s.setSearchQuery);
  const [value, setValue] = useState(searchQuery);
  useEffect(() => {
    if (value === searchQuery) return;
    const timer = setTimeout(() => setSearchQuery(value), 300);
    return () => clearTimeout(timer);
  }, [value, searchQuery, setSearchQuery]);

  function clear() {
    setValue('');
    setSearchQuery('');
  }
  return (
    <div className="catalog-search">
      <Search size={18} strokeWidth={1.5} aria-hidden />
      <input
        type="text"
        value={value}
        onChange={e => setValue(e.target.value)}
        onKeyDown={e => {
          if (e.key === 'Escape') clear();
          if (e.key === 'Enter') setSearchQuery(value);
        }}
        placeholder="Search models or authors"
        aria-label="Search Hugging Face models"
      />
      {value && <button onClick={clear} aria-label="Clear search"><X size={16} strokeWidth={1.5} /></button>}
    </div>
  );
}
