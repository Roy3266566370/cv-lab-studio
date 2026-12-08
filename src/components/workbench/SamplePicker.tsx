import React, { useRef } from 'react';
import { Upload, Image as ImageIcon } from 'lucide-react';
import type { SampleImageItem } from '../../core/types';

export interface SamplePickerProps {
  samples: SampleImageItem[];
  selectedId: string;
  onSelect: (item: SampleImageItem) => void;
  onUploadDataUrl?: (dataUrl: string, fileName: string) => void;
  allowUpload?: boolean;
}

export const SamplePicker: React.FC<SamplePickerProps> = ({
  samples,
  selectedId,
  onSelect,
  onUploadDataUrl,
  allowUpload = true,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file || !onUploadDataUrl) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        onUploadDataUrl(reader.result, file.name);
      }
    };
    reader.readAsDataURL(file);
    e.target.value = '';
  };

  return (
    <div className="flex flex-wrap items-center gap-1.5">
      <span
        className="mr-1 flex items-center gap-1 text-xs font-semibold"
        style={{ color: 'var(--text-muted)' }}
      >
        <ImageIcon className="h-3.5 w-3.5" />
        输入样图:
      </span>

      {samples.map((item) => {
        const active = item.id === selectedId;
        return (
          <button
            key={item.id}
            type="button"
            onClick={() => onSelect(item)}
            className="cursor-pointer rounded-full border px-2.5 py-1 text-xs font-medium transition-all"
            style={
              active
                ? {
                    borderColor: 'var(--accent-primary)',
                    background: 'var(--accent-primary-soft)',
                    color: 'var(--accent-primary)',
                    fontWeight: 600,
                  }
                : {
                    borderColor: 'var(--border-subtle)',
                    background: 'var(--bg-surface)',
                    color: 'var(--text-secondary)',
                  }
            }
          >
            {item.label}
          </button>
        );
      })}

      {allowUpload && onUploadDataUrl && (
        <>
          <input
            ref={inputRef}
            type="file"
            accept="image/*"
            onChange={handleFileChange}
            className="hidden"
          />
          <button
            type="button"
            onClick={() => inputRef.current?.click()}
            className="flex cursor-pointer items-center gap-1 rounded-full border px-2.5 py-1 text-xs font-semibold transition-all"
            style={{
              borderColor: 'var(--border-strong)',
              background: 'var(--bg-surface-solid)',
              color: 'var(--accent-primary)',
            }}
          >
            <Upload className="h-3 w-3" />
            本地图片
          </button>
        </>
      )}
    </div>
  );
};
