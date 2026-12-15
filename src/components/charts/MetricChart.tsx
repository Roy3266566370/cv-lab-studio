import React, { useEffect, useRef } from 'react';
import * as echarts from 'echarts/core';
import { LineChart, BarChart, ScatterChart } from 'echarts/charts';
import {
  GridComponent,
  TooltipComponent,
  LegendComponent,
  MarkPointComponent,
  MarkLineComponent,
} from 'echarts/components';
import { CanvasRenderer } from 'echarts/renderers';
import type { EChartsCoreOption } from 'echarts/core';

echarts.use([
  LineChart,
  BarChart,
  ScatterChart,
  GridComponent,
  TooltipComponent,
  LegendComponent,
  MarkPointComponent,
  MarkLineComponent,
  CanvasRenderer,
]);

export interface MetricChartProps {
  option: EChartsCoreOption;
  height?: number;
  className?: string;
  onDataClick?: (dataIndex: number) => void;
}

export const MetricChart: React.FC<MetricChartProps> = ({
  option,
  height = 260,
  className = '',
  onDataClick,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const chart = echarts.init(el);
    chartRef.current = chart;

    const ro = new ResizeObserver(() => {
      chart.resize();
    });
    ro.observe(el);

    return () => {
      ro.disconnect();
      chart.dispose();
      chartRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (chartRef.current) {
      chartRef.current.setOption(option, { notMerge: true });
    }
  }, [option]);

  useEffect(() => {
    const chart = chartRef.current;
    if (!chart || !onDataClick) return;
    const handleClick = ({ dataIndex }: { dataIndex: number }) => onDataClick(dataIndex);
    chart.on('click', 'series', handleClick);
    return () => {
      if (!chart.isDisposed()) chart.off('click', handleClick);
    };
  }, [onDataClick]);

  return <div ref={containerRef} style={{ width: '100%', height }} className={className} />;
};
