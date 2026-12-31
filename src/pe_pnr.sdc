# pe.sdc, plus one instruction to clock tree synthesis at the end.
source $::env(FALLBACK_SDC)

# Every latch bank opens for the second half of a clock in which nothing uses
# its output: weight, accumulator and configuration in state WB, and q in the
# first ACT clock. Whatever leaves a latch therefore has one more clock.
foreach bank {l_q l_w l_acc l0 l1 l2 l3 l4 l5 l6 l7 l8} {
  set q [get_pins -quiet *${bank}.b*u_l/Q]
  if { [llength $q] > 0 } {
    set_multicycle_path 2 -setup -through $q
    set_multicycle_path 1 -hold  -through $q
  }
}

# Place and route only. By default OpenROAD's clock tree synthesis pads the
# clock of the few always-on flops with some twenty delay buffers to match the
# gated branch, and those burn a quarter of the power. Skew this small is cheaper
# to absorb with hold fixing. LibreLane has no setting for the switch, hence the
# wrapper; if the command ever changes, this does nothing but cost power.
if { [info commands ::clock_tree_synthesis] ne "" && [info commands ::cts_with_padding] eq "" } {
  rename ::clock_tree_synthesis ::cts_with_padding
  proc ::clock_tree_synthesis { args } { ::cts_with_padding {*}$args -no_insertion_delay }
}
