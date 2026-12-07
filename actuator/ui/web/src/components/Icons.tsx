// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026 Iluvatar Labs

import type { SVGProps } from "react";

interface IconProps extends SVGProps<SVGSVGElement> {
  size?: number;
}

const base = (size: number) => ({
  width: size,
  height: size,
  viewBox: "0 0 20 20",
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 1.5,
  strokeLinecap: "round" as const,
  strokeLinejoin: "round" as const,
  "aria-hidden": true as const,
});

export function ActuatorMark({ size = 20, ...rest }: IconProps) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" aria-hidden="true" {...rest}>
      <rect x="2.5" y="2.5" width="19" height="19" rx="5.5" stroke="currentColor" strokeWidth="1.75" />
      <path d="M 7.5 16 L 12 7 L 16.5 16" stroke="currentColor" strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M 9.4 13 H 14.6" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" />
    </svg>
  );
}

export function IconFolder({ size = 16, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <path d="M 2.5 5.5 A 1.5 1.5 0 0 1 4 4 h 3.5 l 1.6 1.8 H 16 a 1.5 1.5 0 0 1 1.5 1.5 v 7.2 A 1.5 1.5 0 0 1 16 16 H 4 a 1.5 1.5 0 0 1 -1.5 -1.5 V 5.5 Z" />
    </svg>
  );
}

export function IconPlus({ size = 16, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <path d="M 10 4 v 12 M 4 10 h 12" />
    </svg>
  );
}

export function IconCube({ size = 16, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <path d="M 10 2.5 L 16.5 6 v 8 L 10 17.5 L 3.5 14 V 6 L 10 2.5 Z" />
      <path d="M 10 10 L 16.5 6 M 10 10 L 3.5 6 M 10 10 v 7.5" />
    </svg>
  );
}

export function IconPuzzle({ size = 16, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <path d="M 4 7.5 A 1.5 1.5 0 0 1 5.5 6 h 2 a 1.75 1.75 0 1 1 3.5 0 H 13 a 1.5 1.5 0 0 1 1.5 1.5 v 2 a 1.75 1.75 0 1 1 0 3.5 v 2 A 1.5 1.5 0 0 1 13 16.5 H 5.5 A 1.5 1.5 0 0 1 4 15 v -7.5 Z" />
    </svg>
  );
}

export function IconServer({ size = 16, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <rect x="3" y="3.5" width="14" height="5" rx="1.5" />
      <rect x="3" y="11.5" width="14" height="5" rx="1.5" />
      <circle cx="6" cy="6" r="0.7" fill="currentColor" stroke="none" />
      <circle cx="6" cy="14" r="0.7" fill="currentColor" stroke="none" />
    </svg>
  );
}

export function IconSidebar({ size = 16, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <rect x="2.5" y="3.5" width="15" height="13" rx="2" />
      <path d="M 7.5 3.5 v 13" />
    </svg>
  );
}

export function IconInspector({ size = 16, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <rect x="2.5" y="3.5" width="15" height="13" rx="2" />
      <path d="M 12.5 3.5 v 13" />
    </svg>
  );
}

export function IconUpload({ size = 16, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <path d="M 10 13 V 4.5 M 6.5 8 L 10 4.5 L 13.5 8" />
      <path d="M 3.5 13.5 v 1.5 a 1.5 1.5 0 0 0 1.5 1.5 h 10 a 1.5 1.5 0 0 0 1.5 -1.5 v -1.5" />
    </svg>
  );
}

/** Downloaded from the internet (a dataset from Hugging Face): Lucide's cloud-download, drawn on its own 24 grid. */
export function IconCloudDown({ size = 16, ...rest }: IconProps) {
  return (
    <svg {...base(size)} viewBox="0 0 24 24" strokeWidth={1.8} {...rest}>
      <path d="M 12 13 v 8" />
      <path d="M 8 17 l 4 4 l 4 -4" />
      <path d="M 4.393 15.269 A 7 7 0 1 1 15.71 8 h 1.79 a 4.5 4.5 0 0 1 2.436 8.284" />
    </svg>
  );
}

export function IconPlay({ size = 16, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <path d="M 6.5 4.5 L 15.5 10 l -9 5.5 v -11 Z" />
    </svg>
  );
}

export function IconStop({ size = 16, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <rect x="5" y="5" width="10" height="10" rx="1.5" />
    </svg>
  );
}

export function IconCheck({ size = 16, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <path d="M 4.5 10.5 L 8.2 14.2 L 15.5 6.5" />
    </svg>
  );
}

export function IconAlert({ size = 16, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <path d="M 10 3.5 L 17 16 H 3 L 10 3.5 Z" />
      <path d="M 10 8.2 v 3.5 M 10 14 h 0.01" />
    </svg>
  );
}

export function IconChat({ size = 16, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <path d="M 3.5 5.5 A 2 2 0 0 1 5.5 3.5 h 9 a 2 2 0 0 1 2 2 v 6.5 a 2 2 0 0 1 -2 2 H 8.5 L 4.5 17 v -3 h -1 V 5.5 Z" />
    </svg>
  );
}

export function IconCompare({ size = 16, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <rect x="2.5" y="4" width="6.5" height="12" rx="1.5" />
      <rect x="11" y="4" width="6.5" height="12" rx="1.5" />
    </svg>
  );
}

export function IconExport({ size = 16, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <path d="M 10 3.5 V 12 M 6.5 8.5 L 10 12 l 3.5 -3.5" />
      <path d="M 3.5 13.5 v 1.5 a 1.5 1.5 0 0 0 1.5 1.5 h 10 a 1.5 1.5 0 0 0 1.5 -1.5 v -1.5" />
    </svg>
  );
}

export function IconCopy({ size = 15, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <rect x="7" y="7" width="9" height="9" rx="1.5" />
      <path d="M 13 7 V 5.5 A 1.5 1.5 0 0 0 11.5 4 h -6 A 1.5 1.5 0 0 0 4 5.5 v 6 A 1.5 1.5 0 0 0 5.5 13 H 7" />
    </svg>
  );
}

export function IconSun({ size = 15, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <circle cx="10" cy="10" r="3.2" />
      <path d="M 10 2.8 v 1.7 M 10 15.5 v 1.7 M 2.8 10 h 1.7 M 15.5 10 h 1.7 M 4.9 4.9 l 1.2 1.2 M 13.9 13.9 l 1.2 1.2 M 15.1 4.9 l -1.2 1.2 M 6.1 13.9 l -1.2 1.2" />
    </svg>
  );
}

export function IconMoon({ size = 15, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <path d="M 15.8 12.2 A 6.2 6.2 0 0 1 7.8 4.2 a 6.4 6.4 0 1 0 8 8 Z" />
    </svg>
  );
}

export function IconTrash({ size = 15, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <path d="M 4 6 h 12 M 7.5 6 V 4.5 a 1 1 0 0 1 1 -1 h 3 a 1 1 0 0 1 1 1 V 6 M 6 6 l 0.7 9.5 a 1.5 1.5 0 0 0 1.5 1.4 h 3.6 a 1.5 1.5 0 0 0 1.5 -1.4 L 14 6" />
    </svg>
  );
}

export function IconSend({ size = 15, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <path d="M 16.5 3.5 L 9.5 10.5 M 16.5 3.5 L 11.8 16.5 l -2.3 -6 l -6 -2.3 l 13 -4.7 Z" />
    </svg>
  );
}

export function IconRefresh({ size = 15, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <path d="M 15.5 10 a 5.5 5.5 0 1 1 -1.3 -3.6 M 15.5 4 v 2.8 h -2.8" />
    </svg>
  );
}

export function IconEdit({ size = 14, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <path d="M 13.5 3.5 L 16.5 6.5 L 7 16 H 4 v -3 l 9.5 -9.5 Z" />
    </svg>
  );
}

export function IconSearch({ size = 15, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <circle cx="9" cy="9" r="5.5" />
      <path d="M 13.2 13.2 L 16.8 16.8" />
    </svg>
  );
}

export function IconSliders({ size = 15, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <path d="M 3.5 6 h 13 M 3.5 14 h 13" />
      <circle cx="7.5" cy="6" r="2" fill="var(--surface, #fff)" />
      <circle cx="12.5" cy="14" r="2" fill="var(--surface, #fff)" />
    </svg>
  );
}

export function IconChevronRight({ size = 14, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <path d="M 7.5 5 L 12.5 10 L 7.5 15" />
    </svg>
  );
}

export function IconX({ size = 14, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <path d="M 5 5 L 15 15 M 15 5 L 5 15" />
    </svg>
  );
}

export function IconArrowUp({ size = 15, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <path d="M 10 15.5 V 4.5 M 5.5 9 L 10 4.5 L 14.5 9" />
    </svg>
  );
}

export function IconCpu({ size = 14, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <rect x="5" y="5" width="10" height="10" rx="1.8" />
      <path d="M 8 2.5 v 2.5 M 12 2.5 v 2.5 M 8 15 v 2.5 M 12 15 v 2.5 M 2.5 8 h 2.5 M 2.5 12 h 2.5 M 15 8 h 2.5 M 15 12 h 2.5" />
    </svg>
  );
}

export function IconRotateCcw({ size = 14, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <path d="M 4.5 10 a 5.5 5.5 0 1 0 1.4 -3.7 M 4.5 4 v 2.8 h 2.8" />
    </svg>
  );
}

export function IconGear({ size = 15, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <circle cx="10" cy="10" r="2.6" />
      <path d="M 10 2.8 v 2 M 10 15.2 v 2 M 2.8 10 h 2 M 15.2 10 h 2 M 4.9 4.9 l 1.4 1.4 M 13.7 13.7 l 1.4 1.4 M 15.1 4.9 l -1.4 1.4 M 6.3 13.7 l -1.4 1.4" />
    </svg>
  );
}

export function IconMore({ size = 15, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <circle cx="5" cy="10" r="0.9" fill="currentColor" />
      <circle cx="10" cy="10" r="0.9" fill="currentColor" />
      <circle cx="15" cy="10" r="0.9" fill="currentColor" />
    </svg>
  );
}

export function IconChevronDown({ size = 12, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <path d="M 5 7.5 L 10 12.5 L 15 7.5" />
    </svg>
  );
}

export function IconFile({ size = 13, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <path d="M 11.5 2.5 H 5.5 A 1.5 1.5 0 0 0 4 4 v 12 a 1.5 1.5 0 0 0 1.5 1.5 h 9 A 1.5 1.5 0 0 0 16 16 V 7 Z" />
      <path d="M 11.5 2.5 V 7 H 16" />
    </svg>
  );
}

export function IconSortArrow({ size = 10, ...rest }: IconProps) {
  return (
    <svg {...base(size)} {...rest}>
      <path d="M 6 8 L 10 4 L 14 8 M 10 4 v 12" />
    </svg>
  );
}
