"""Train and lock the twelve fresh roots for the clean-head feedback study."""

from research.bpd_foundations.wemm_theta01.prepare_gsf_localization import EARLIER as LOCALIZATION_PILOTS, main


SEEDS = (2077, 2081, 2083, 2087, 2089, 2099, 2111, 2113, 2129, 2131, 2137, 2141)
NAMESPACE = "BPD/wemm-theta/gsf-clean-head-feedback/v1"
EARLIER = (*LOCALIZATION_PILOTS, "gsf_localization_metrics.json")


if __name__ == "__main__":
    main(SEEDS, NAMESPACE, EARLIER)
