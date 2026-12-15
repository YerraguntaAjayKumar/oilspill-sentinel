import React, { useEffect, useRef, useState } from 'react';
import { UploadCloud, FileCheck, AlertCircle, ClipboardPaste } from 'lucide-react';

interface FileUploadProps {
  onFileSelect: (file: File) => void;
  acceptedFormats?: string[];
  maxSizeMB?: number;
  isLoading?: boolean;
}

// Clipboard images arrive as raw blobs (often with no filename), so map the
// MIME type to an extension the backend recognises.
const MIME_EXTENSION: Record<string, string> = {
  'image/png': 'png',
  'image/jpeg': 'jpg',
  'image/jpg': 'jpg',
  'image/tiff': 'tif',
  'image/webp': 'webp',
  'image/bmp': 'bmp',
};

const fileFromBlob = (blob: Blob): File => {
  const ext = MIME_EXTENSION[blob.type] || 'png';
  const name = `pasted-sar-image-${Date.now()}.${ext}`;
  return new File([blob], name, { type: blob.type || 'image/png' });
};

export const FileUpload: React.FC<FileUploadProps> = ({
  onFileSelect,
  acceptedFormats = ['.tif', '.tiff', '.png', '.jpg', '.jpeg'],
  maxSizeMB = 500,
  isLoading = false,
}) => {
  const [dragActive, setDragActive] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const validateAndHandle = (file: File) => {
    setError(null);
    const suffix = '.' + file.name.split('.').pop()?.toLowerCase();
    if (!acceptedFormats.includes(suffix)) {
      setError(`Unsupported format. Accepted: ${acceptedFormats.join(', ')}`);
      return;
    }
    if (file.size > maxSizeMB * 1024 * 1024) {
      setError(`File size exceeds limit of ${maxSizeMB} MB`);
      return;
    }
    setSelectedFile(file);
    onFileSelect(file);
  };

  // --- Clipboard paste (Ctrl/Cmd+V anywhere on the page) ---
  useEffect(() => {
    const handlePaste = (e: ClipboardEvent) => {
      if (isLoading) return;
      const items = e.clipboardData?.items;
      if (!items) return;
      for (let i = 0; i < items.length; i++) {
        if (items[i].type.startsWith('image/')) {
          const blob = items[i].getAsFile();
          if (blob) {
            e.preventDefault();
            validateAndHandle(fileFromBlob(blob));
          }
          return;
        }
      }
    };
    window.addEventListener('paste', handlePaste);
    return () => window.removeEventListener('paste', handlePaste);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isLoading, acceptedFormats, maxSizeMB]);

  const handlePasteButton = async () => {
    if (isLoading) return;
    try {
      if (!navigator.clipboard || !('read' in navigator.clipboard)) {
        setError('Clipboard read is not supported here — press Ctrl+V to paste instead.');
        return;
      }
      const items = await navigator.clipboard.read();
      for (const item of items) {
        const imageType = item.types.find((t) => t.startsWith('image/'));
        if (imageType) {
          const blob = await item.getType(imageType);
          validateAndHandle(fileFromBlob(blob));
          return;
        }
      }
      setError('No image found in the clipboard. Copy an image first, then paste.');
    } catch {
      setError('Clipboard access was blocked — press Ctrl+V to paste, or browse a file.');
    }
  };

  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true);
    } else if (e.type === 'dragleave') {
      setDragActive(false);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      validateAndHandle(e.dataTransfer.files[0]);
    }
  };

  const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      validateAndHandle(e.target.files[0]);
    }
  };

  return (
    <div className="w-full space-y-3">
      <div
        onDragEnter={handleDrag}
        onDragLeave={handleDrag}
        onDragOver={handleDrag}
        onDrop={handleDrop}
        onClick={() => inputRef.current?.click()}
        className={`relative border-2 border-dashed rounded-lg p-8 flex flex-col items-center justify-center cursor-pointer transition-all ${
          dragActive
            ? 'border-accent-cyan bg-cyan-950/20'
            : selectedFile
            ? 'border-emerald-600/60 bg-emerald-950/10'
            : 'border-border-custom hover:border-slate-500 bg-bg-card/40'
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept={acceptedFormats.join(',')}
          onChange={handleChange}
          disabled={isLoading}
          className="hidden"
        />

        {selectedFile ? (
          <div className="flex flex-col items-center text-center space-y-2">
            <div className="p-3 bg-emerald-950/40 border border-emerald-800/60 rounded-full text-status-success">
              <FileCheck className="w-8 h-8" />
            </div>
            <div className="font-mono text-sm text-text-primary font-medium">{selectedFile.name}</div>
            <div className="text-xs text-text-secondary font-mono">
              {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB • Ready for analysis
            </div>
          </div>
        ) : (
          <div className="flex flex-col items-center text-center space-y-3">
            <div className="p-3 bg-slate-800/60 border border-border-custom rounded-full text-accent-cyan">
              <UploadCloud className="w-8 h-8" />
            </div>
            <div className="space-y-1">
              <p className="text-sm font-medium text-text-primary">
                Drag and drop Sentinel-1 SAR image, or <span className="text-accent-cyan">browse files</span>
              </p>
              <p className="text-xs text-text-secondary">
                PNG, JPEG, or TIFF for analysis (up to {maxSizeMB} MB)
              </p>
              <p className="text-xs text-text-secondary">Use the original georeferenced GeoTIFF to enable map tracking.</p>
            </div>
          </div>
        )}
      </div>

      <button
        type="button"
        onClick={handlePasteButton}
        disabled={isLoading}
        className="w-full flex items-center justify-center space-x-2 py-2 px-4 rounded-lg border border-border-custom bg-bg-card/40 hover:border-accent-cyan hover:bg-cyan-950/20 disabled:opacity-40 disabled:cursor-not-allowed text-xs font-mono text-text-primary transition-all"
      >
        <ClipboardPaste className="w-4 h-4 text-accent-cyan" />
        <span>Paste as PNG for analysis</span>
        <span className="text-text-secondary/70">(or press Ctrl+V)</span>
      </button>

      {error && (
        <div className="flex items-center space-x-2 text-xs text-status-danger bg-red-950/30 border border-red-900/40 p-2.5 rounded">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}
    </div>
  );
};
