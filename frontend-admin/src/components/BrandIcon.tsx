interface BrandIconProps {
  className?: string;
  decorative?: boolean;
}

export default function BrandIcon({
  className = "h-8 w-8",
  decorative = false,
}: BrandIconProps) {
  return (
    <img
      src="/mnemos.svg"
      className={className}
      alt={decorative ? "" : "Mnemos"}
      aria-hidden={decorative || undefined}
    />
  );
}
