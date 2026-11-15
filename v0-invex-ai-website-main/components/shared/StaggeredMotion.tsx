import { motion, HTMLMotionProps } from "framer-motion";
import { animationTokens, motionVariants } from "@/lib/animations";

interface StaggeredMotionProps extends Omit<HTMLMotionProps<"div">, "children" | "variants"> {
  children: React.ReactNode;
  staggerDelay?: number;
  containerVariants?: typeof motionVariants.staggerContainer;
  itemVariants?: typeof motionVariants.staggerItem;
}

export function StaggeredMotion({
  children,
  staggerDelay = animationTokens.stagger.item,
  containerVariants = motionVariants.staggerContainer,
  itemVariants = motionVariants.staggerItem,
  className,
  ...props
}: StaggeredMotionProps) {
  const childArray = React.Children.toArray(children);

  return (
    <motion.div variants={containerVariants} className={className} {...props}>
      {childArray.map((child, index) =>
        React.isValidElement(child)
          ? React.cloneElement(child as React.ReactElement<any>, {
              key: child.key || index,
              variants: itemVariants,
              style: {
                ...(child.props.style as React.CSSProperties),
                transitionDelay: staggerDelay * index,
              },
            })
          : child
      )}
    </motion.div>
  );
}

export function StaggeredList<T>({
  items,
  renderItem,
  staggerDelay = animationTokens.stagger.item,
  containerVariants = motionVariants.staggerContainer,
  itemVariants = motionVariants.staggerItem,
  className,
  ...props
}: {
  items: T[];
  renderItem: (item: T, index: number) => React.ReactNode;
  staggerDelay?: number;
  containerVariants?: typeof motionVariants.staggerContainer;
  itemVariants?: typeof motionVariants.staggerItem;
  className?: string;
} & Omit<HTMLMotionProps<"div">, "children">) {
  return (
    <motion.div variants={containerVariants} className={className} {...props}>
      {items.map((item, index) => (
        <motion.div key={index} variants={itemVariants} style={{ transitionDelay: staggerDelay * index }}>
          {renderItem(item, index)}
        </motion.div>
      ))}
    </motion.div>
  );
}