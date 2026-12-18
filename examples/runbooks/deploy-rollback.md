# Deploy rollback

If error rates spike within 15 minutes of a deploy, roll back first and investigate after. Do not debug forward on a broken release.

Roll back by redeploying the previous tagged release, then verify health checks and error rates return to baseline.

After rollback, freeze deploys until the root cause is identified and a fix is reviewed.
