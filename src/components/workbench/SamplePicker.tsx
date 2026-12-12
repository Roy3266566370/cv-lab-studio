import { IMAGE_LIMITS, IMAGE_TYPES, useLocalImage } from './useLocalImage';
import React, { useRef, useState } from 'react';
import { Upload, Image as ImageIcon } from 'lucide-react';
import type { SampleImageItem } from '../../core/types';

export interface SamplePickerProps {
  samples: SampleImageItem[];
  selectedId: string;
  onSelect: (item: SampleImageItem) => void;
  onUpload?: (file: File) => void;
  uploadError?: string;
  allowUpload?: boolean;
}

export function useSampleImage(initial: SampleImageItem) {
  const [selectedSample, setSelectedSample] = useState(initial);
  const upload = useLocalImage();
  return {
    selectedSample,
    pickerProps: {
      selectedId: selectedSample.id,
      onSelect(item: SampleImageItem) {
        upload.clear();
        setSelectedSample(item);
      },
      onUpload(file: File) {
        upload.select(file, url => setSelectedSample({ id: 'custom', url, label: file.name }));
      },
      uploadError: upload.error,
    },
  };
}

export const SamplePicker: React.FC<SamplePickerProps> = ({
  samples,
  selectedId,
  onSelect,
  onUpload,
  uploadError,
  allowUpload = true,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (file) onUpload?.(file);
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

      {allowUpload && onUpload && (
        <>
          <input
            ref={inputRef}
            type="file"
            accept={IMAGE_TYPES.join(',')}
            aria-label="选择本地图片"
            onChange={handleFileChange}
            className="hidden"
          />
          <button
            type="button"
            title={IMAGE_LIMITS}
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
          {uploadError && <span role="alert" className="w-full text-xs text-rose-700">{uploadError}</span>}
        </>
      )}
    </div>
  );
};
