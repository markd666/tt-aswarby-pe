# Standard LibreLane constraints plus one refinement.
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

# The command and data pins are held from strobe high until done, and strobe takes
# two clocks through the synchroniser, so a command uses them in their second clock.
set pins [get_ports {ui_in[*] uio_in[0] uio_in[1] uio_in[2]}]
set_multicycle_path 2 -setup -from $pins
set_multicycle_path 1 -hold  -from $pins
