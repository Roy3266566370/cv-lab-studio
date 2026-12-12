import type { useCameraStream } from './useCameraStream';

export function CameraDevicePicker({ devices, deviceId, selectDevice }: ReturnType<typeof useCameraStream>['devicePicker']) {
  if (!devices.length && !deviceId) return null;
  return (
    <select
      aria-label="选择摄像头"
      className="max-w-48 rounded-lg border border-slate-300 bg-white px-2 py-1.5 text-xs text-slate-800"
      value={deviceId}
      onChange={event => selectDevice(event.target.value)}
    >
      <option value="">默认摄像头</option>
      {deviceId && !devices.some(d => d.deviceId === deviceId) && <option value={deviceId}>所选摄像头不可用</option>}
      {devices.map((d, i) => <option key={d.deviceId} value={d.deviceId}>{d.label || `摄像头 ${i + 1}`}</option>)}
    </select>
  );
}
