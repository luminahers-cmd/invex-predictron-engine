import { cn } from "@/lib/utils";

interface DataGridProps {
  children: React.ReactNode;
  className?: string;
  columns?: 1 | 2 | 3 | 4 | 6 | 12;
  gap?: "sm" | "md" | "lg";
  responsive?: boolean;
}

const gapClasses = {
  sm: "gap-3",
  md: "gap-4",
  lg: "gap-6",
};

export function DataGrid({
  children,
  className,
  columns = 12,
  gap = "md",
  responsive = true,
}: DataGridProps) {
  const colClass = responsive ? `grid-cols-12 lg:grid-cols-${columns}` : `grid-cols-${columns}`;

  return (
    <div className={cn("grid", colClass, gapClasses[gap], className)}>
      {children}
    </div>
  );
}

interface GridItemProps {
  children: React.ReactNode;
  className?: string;
  colSpan?: 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12;
  colStart?: 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12;
  lgColSpan?: 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12;
  lgColStart?: 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12;
}

export function GridItem({
  children,
  className,
  colSpan = 12,
  colStart,
  lgColSpan,
  lgColStart,
}: GridItemProps) {
  const spanClass = lgColSpan ? `col-span-${colSpan} lg:col-span-${lgColSpan}` : `col-span-${colSpan}`;
  const startClass = colStart ? `col-start-${colStart}` : "";
  const lgStartClass = lgColStart ? `lg:col-start-${lgColStart}` : "";

  return <div className={cn(spanClass, startClass, lgStartClass, className)}>{children}</div>;
}

export function KPIRow({
  children,
  className,
  columns = 4,
}: {
  children: React.ReactNode;
  className?: string;
  columns?: 2 | 3 | 4;
}) {
  return (
    <DataGrid columns={columns} gap="md" className={cn("col-span-12", className)}>
      {children}
    </DataGrid>
  );
}