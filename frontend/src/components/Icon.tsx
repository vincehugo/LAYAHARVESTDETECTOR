const paths = {
  mark: "M3 9V3h6 M15 3h6v6 M21 15v6h-6 M9 21H3v-6 M12 8a4 4 0 1 0 0 8a4 4 0 0 0 0-8",
  camera: "M3 7h4l2-3h6l2 3h4v13H3z M12 9a4 4 0 1 0 0 8a4 4 0 0 0 0-8",
  gallery: "M3 4h18v16H3z M4 17l5-5 4 4 3-3 5 5 M15 8h1",
  scan: "M3 9V3h6 M15 3h6v6 M21 15v6h-6 M9 21H3v-6 M8 12h8",
  refresh: "M4 10a8 8 0 1 1 1 8 M4 4v6h6",
  check: "M4 12l5 5L20 6",
  info: "M12 10v7 M12 6v1 M12 2a10 10 0 1 1 0 20a10 10 0 0 1 0-20",
  warning: "M12 3 2 21h20L12 3z M12 9v5 M12 17v.5",
  signal: "M3 19v-3 M8 19v-7 M13 19V8 M18 19V4",
  arrow: "M4 12h15 M14 6l6 6-6 6",
};
export function Icon({
  name,
  size = 22,
}: {
  name: keyof typeof paths;
  size?: number;
}) {
  return (
    <svg
      aria-hidden="true"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinejoin="round"
      strokeLinecap="round"
    >
      <path d={paths[name]} />
    </svg>
  );
}
