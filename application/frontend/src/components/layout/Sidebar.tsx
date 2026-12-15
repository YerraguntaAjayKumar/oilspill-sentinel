import React from 'react';
import { NavLink } from 'react-router-dom';
import {
  LayoutDashboard,
  Scan,
  Navigation,
  BarChart3,
  GitCompare,
  Database,
  History,
  Server,
  Settings,
  Radio,
} from 'lucide-react';

interface SidebarProps {
  collapsed?: boolean;
}

export const Sidebar: React.FC<SidebarProps> = ({ collapsed = false }) => {
  const navItems = [
    { label: 'Dashboard', path: '/', icon: LayoutDashboard },
    { label: 'SAR Analysis', path: '/analysis', icon: Scan },
    { label: 'Oil Slick Drift', path: '/drift', icon: Navigation },
    { label: 'Spill Tracking', path: '/tracking', icon: Navigation },
    { label: 'Model Performance', path: '/performance', icon: BarChart3 },
    { label: 'Oil vs Look-Alike', path: '/classification', icon: GitCompare },
    { label: 'Dataset Explorer', path: '/dataset', icon: Database },
    { label: 'Analysis History', path: '/history', icon: History },
    { label: 'Model Registry', path: '/registry', icon: Server },
    { label: 'System Settings', path: '/settings', icon: Settings },
  ];

  return (
    <aside
      className={`h-screen bg-[#070C16] border-r border-border-custom flex flex-col justify-between transition-all duration-300 z-30 select-none ${
        collapsed ? 'w-16' : 'w-64'
      }`}
    >
      {/* Brand Header */}
      <div>
        <div className="h-16 flex items-center px-4 border-b border-border-custom/80 space-x-3">
          <div className="p-2 bg-gradient-to-br from-cyan-500 to-blue-600 rounded-lg shadow-md shadow-cyan-950/50 text-white shrink-0">
            <Radio className="w-5 h-5 animate-pulse" />
          </div>
          {!collapsed && (
            <div className="overflow-hidden">
              <h1 className="font-mono font-bold text-sm tracking-wider text-text-primary uppercase flex items-center space-x-1.5">
                <span>SAR SENTINEL</span>
              </h1>
              <p className="text-[10px] font-mono text-accent-cyan tracking-widest uppercase">
                SIH26143 Platform
              </p>
            </div>
          )}
        </div>

        {/* Navigation Items */}
        <nav className="p-3 space-y-1 mt-2">
          {navItems.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.path}
                to={item.path}
                end={item.path === '/'}
                className={({ isActive }) =>
                  `flex items-center space-x-3 px-3 py-2.5 rounded-md text-xs font-medium transition-all ${
                    isActive
                      ? 'bg-cyan-950/50 text-accent-cyan border-l-2 border-accent-cyan font-semibold shadow-inner'
                      : 'text-text-secondary hover:text-text-primary hover:bg-slate-850/50 hover:bg-[#0D1525]'
                  }`
                }
              >
                <Icon className="w-4 h-4 shrink-0" />
                {!collapsed && <span className="tracking-wide">{item.label}</span>}
              </NavLink>
            );
          })}
        </nav>
      </div>

      {/* System Status Footer */}
      {!collapsed && (
        <div className="p-4 border-t border-border-custom/80 bg-[#060911]">
          <div className="p-3 bg-bg-card/70 border border-border-custom rounded-md space-y-1.5">
            <div className="flex items-center justify-between text-[11px] font-mono">
              <span className="text-text-secondary">U-Net Model</span>
              <span className="text-status-success font-semibold flex items-center space-x-1">
                <span className="w-1.5 h-1.5 rounded-full bg-status-success inline-block animate-ping" />
                <span>ACTIVE</span>
              </span>
            </div>
            <div className="text-[10px] text-text-secondary/80 font-mono truncate">
              unet_deep_sar_sentinel
            </div>
            <div className="pt-1 border-t border-border-custom/40 flex justify-between text-[10px] text-text-secondary font-mono">
              <span>Val Dice: 0.8387</span>
              <span>τ: 0.60</span>
            </div>
          </div>
        </div>
      )}
    </aside>
  );
};
